// pursuit_local_planner — move_base local planner that drives straight and smooth to the next waypoint.
//
// DWA picks a new (v, w) out of a sampled window every cycle, so nothing keeps the heading constant: the command
// flips left/right around the path and the whole route wobbles. This planner has no sampling:
//   1. carrot  = the farthest point of the global plan (up to lookahead_max) that the robot can reach in a straight
//                line (footprint + los_margin swept along the line is free in the local costmap). With nothing in
//                the way the carrot is the goal itself → one straight line to the waypoint. Otherwise the point
//                lookahead_min ahead on the plan.
//   2. ROTATE  in place until the carrot is straight ahead (only when the heading error is large:
//                > rotate_start from standstill, > rotate_enter while driving; leaves at < rotate_exit).
//   3. DRIVE   pure pursuit: w = v * 2 sin(a) / L. Continuous in the robot pose, so no left/right flipping.
//                v slows down for curvature and for the goal (never below min_vel_x = Tracer deadband).
//   4. at the goal (xy_goal_tolerance, latched) rotate to the goal yaw.
// Safety: every command is simulated sim_time ahead with the real footprint in the local costmap. Blocked →
// retry with the on-plan carrot, then a few slow arcs next to the wanted one, then return false
// (move_base stops, replans, runs recovery) — same contract as DWA.
#include <algorithm>
#include <cmath>
#include <mutex>
#include <string>
#include <vector>

#include <costmap_2d/cost_values.h>
#include <costmap_2d/costmap_2d_ros.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/Twist.h>
#include <nav_core/base_local_planner.h>
#include <nav_msgs/Path.h>
#include <pluginlib/class_list_macros.h>
#include <ros/ros.h>
#include <std_msgs/String.h>
#include <tf2/utils.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#include <tf2_ros/buffer.h>

namespace pursuit_local_planner {

namespace {
double norm(double a) { return std::atan2(std::sin(a), std::cos(a)); }
double clamp(double v, double lo, double hi) { return std::max(lo, std::min(hi, v)); }
struct P2 { double x, y; };
}  // namespace

class PursuitPlannerROS : public nav_core::BaseLocalPlanner {
 public:
  PursuitPlannerROS() = default;

  void initialize(std::string name, tf2_ros::Buffer* tf, costmap_2d::Costmap2DROS* costmap_ros) override {
    if (initialized_) return;
    tf_ = tf;
    costmap_ros_ = costmap_ros;
    global_frame_ = costmap_ros_->getGlobalFrameID();
    ros::NodeHandle nh("~/" + name);
    nh.param("max_vel_x", max_v_, 0.22);
    nh.param("min_vel_x", min_v_, 0.10);            // Tracer deadband: slower commands get boosted to this anyway
    nh.param("max_vel_theta", max_w_, 0.35);        // in-place rotation
    nh.param("min_in_place_vel_theta", min_w_, 0.30);
    nh.param("rot_gain", rot_gain_, 1.2);
    nh.param("max_drive_vel_theta", max_drive_w_, 0.25);  // |w| while driving
    nh.param("lookahead_min", la_min_, 0.6);
    nh.param("lookahead_max", la_max_, 2.5);
    nh.param("lookahead_curv", la_curv_, 1.0);      // pursuit length is capped at this (far carrot → still turns toward it)
    nh.param("los_margin", los_margin_, 0.10);
    nh.param("use_los", use_los_, true);
    nh.param("rotate_start", rot_start_, 0.20);
    nh.param("rotate_enter", rot_enter_, 0.60);
    nh.param("rotate_exit", rot_exit_, 0.08);
    nh.param("xy_goal_tolerance", xy_tol_, 0.15);
    nh.param("yaw_goal_tolerance", yaw_tol_, 0.15);
    nh.param("goal_decel", goal_decel_, 0.15);
    nh.param("sim_time", sim_time_, 1.5);
    nh.param("prune_window", prune_window_, 1.5);
    nh.param("carrot_switch", carrot_switch_, 0.5);  // take a new LOS carrot only if it is this much farther along [m]
    // 12/01 robot run: Tracer yaw responds 0.75 s late and 1.2x (LS; 1.4-1.9x for |w| < 0.12) too strong while driving.
    nh.param("collision_margin", margin_, 0.05);   // driving checks: footprint grown by this [m] (tracking error)
    nh.param("latency", latency_, 0.5);            // driving checks start where the last command takes the robot [s]
    nh.param("drive_w_gain", w_gain_, 1.2);
    nh.param("rot_latency", rot_latency_, 0.4);    // in-place turns: stop when heading + w * this is aligned [s]        // sent w = wanted w / gain while driving
    plan_pub_ = nh.advertise<nav_msgs::Path>("global_plan", 1);
    local_pub_ = nh.advertise<nav_msgs::Path>("local_plan", 1);
    state_pub_ = nh.advertise<std_msgs::String>("state", 5);
    initialized_ = true;
    ROS_INFO("[PURSUIT] local planner ready: v %.2f~%.2f, lookahead %.1f~%.1f m (LOS %s), goal tol %.2f m / %.2f rad",
             min_v_, max_v_, la_min_, la_max_, use_los_ ? "on" : "off", xy_tol_, yaw_tol_);
  }

  bool setPlan(const std::vector<geometry_msgs::PoseStamped>& plan) override {
    if (!initialized_ || plan.empty()) return false;
    const auto& g = plan.back();
    double gyaw = tf2::getYaw(g.pose.orientation);
    bool new_goal = plan_.empty() || g.header.frame_id != plan_.back().header.frame_id ||
                    std::hypot(g.pose.position.x - plan_.back().pose.position.x,
                               g.pose.position.y - plan_.back().pose.position.y) > 0.05 ||
                    std::fabs(norm(gyaw - tf2::getYaw(plan_.back().pose.orientation))) > 0.05;
    plan_ = plan;
    idx_ = 0;
    if (new_goal || reached_) {
      xy_latched_ = false;
      settle_ = 0;
      rotating_ = false;
      rot_forced_ = false;
      have_carrot_ = false;
      goal_rot_forced_ = false;
      escape_until_ = ros::Time();
    }
    reached_ = false;
    return true;
  }

  bool isGoalReached() override { return initialized_ && reached_; }

  bool computeVelocityCommands(geometry_msgs::Twist& cmd) override {
    cmd = geometry_msgs::Twist();
    if (!initialized_ || plan_.empty()) return false;
    geometry_msgs::PoseStamped rp;
    if (!costmap_ros_->getRobotPose(rp)) return fail("no robot pose");
    const double rx = rp.pose.position.x, ry = rp.pose.position.y, ryaw = tf2::getYaw(rp.pose.orientation);

    // ---- plan → local costmap frame (odom); map→odom jumps just move the carrot a little ----
    std::vector<P2> pts(plan_.size());
    double goal_yaw;
    try {
      geometry_msgs::TransformStamped T =
          tf_->lookupTransform(global_frame_, plan_.front().header.frame_id, ros::Time(0), ros::Duration(0.2));
      const double ty = tf2::getYaw(T.transform.rotation), c = std::cos(ty), s = std::sin(ty);
      for (size_t i = 0; i < plan_.size(); ++i) {
        const auto& p = plan_[i].pose.position;
        pts[i] = {T.transform.translation.x + c * p.x - s * p.y, T.transform.translation.y + s * p.x + c * p.y};
      }
      goal_yaw = norm(tf2::getYaw(plan_.back().pose.orientation) + ty);
    } catch (const tf2::TransformException& e) {
      return fail(std::string("tf: ") + e.what());
    }
    const P2 goal = pts.back();

    costmap_2d::Costmap2D* cm = costmap_ros_->getCostmap();
    boost::unique_lock<costmap_2d::Costmap2D::mutex_t> lock(*cm->getMutex());
    const std::vector<geometry_msgs::Point> fp = costmap_ros_->getRobotFootprint();

    // ---- at the goal: turn to the goal yaw ----
    const double dg = std::hypot(goal.x - rx, goal.y - ry);
    if (!xy_latched_ && dg < xy_tol_) xy_latched_ = true;
    if (xy_latched_) {
      const double e = norm(goal_yaw - ryaw);
      const double e_pred = e - last_w_ * rot_latency_;  // 12/01: lag-aware stop (see ROTATE)
      if (std::fabs(e) < 0.5 * yaw_tol_ || (settle_ > 0 && std::fabs(e) < yaw_tol_) ||
          (std::fabs(e) < yaw_tol_ + 0.25 && e * last_w_ > 0 && std::fabs(e_pred) < 0.5 * yaw_tol_)) {
        last_w_ = 0.0;
        if (++settle_ >= 3) reached_ = true;
        last_v_ = 0.0;
        return report("GOAL_SETTLE", dg, e, 0, 0, rx, ry, goal);
      }
      settle_ = 0;
      double dir = e > 0 ? 1.0 : -1.0;
      double left = std::fabs(e);
      if (goal_rot_forced_) { dir = goal_rot_dir_; left = dir * e > 0 ? std::fabs(e) : 2.0 * M_PI - std::fabs(e); }
      if (!rotationClear(cm, fp, rx, ry, ryaw, dir, std::min(left, 0.5))) {
        if (!goal_rot_forced_ && rotationClear(cm, fp, rx, ry, ryaw, -dir, 0.5)) {
          goal_rot_forced_ = true;  // 12/01: short way blocked → long way round
          goal_rot_dir_ = -dir;
          dir = -dir;
          left = 2.0 * M_PI - std::fabs(e);
        } else {
          // 12/01: position reached but the robot cannot turn here (tight spot). Failing only ends in an abort after
          // recovery; accept the position instead so the next goal can be planned from here.
          ROS_WARN("[PURSUIT] goal yaw rotation blocked both ways → goal accepted at position (yaw off %.0f deg)",
                   std::fabs(e) * 180.0 / M_PI);
          reached_ = true;
          last_v_ = 0.0;
          return report("GOAL_NOYAW", dg, e, 0, 0, rx, ry, goal);
        }
      }
      cmd.angular.z = dir * clamp(rot_gain_ * left, min_w_, max_w_);
      last_v_ = 0.0;
      last_w_ = cmd.angular.z;
      return report("GOAL_ROTATE", dg, e, 0, cmd.angular.z, rx, ry, goal);
    }

    // ---- closest plan point (forward only) and arc length from it ----
    {
      double best = 1e18, acc = 0.0;
      size_t bi = idx_;
      for (size_t i = idx_; i < pts.size(); ++i) {
        if (i > idx_) acc += std::hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
        if (acc > prune_window_) break;
        const double d = std::hypot(pts[i].x - rx, pts[i].y - ry);
        if (d < best) { best = d; bi = i; }
      }
      idx_ = bi;
    }
    std::vector<double> arc(pts.size(), 0.0);
    for (size_t i = idx_ + 1; i < pts.size(); ++i)
      arc[i] = arc[i - 1] + std::hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
    const double remaining = arc.back();
    publishPlan(pts);

    // ---- carrot ----
    size_t near_i = pts.size() - 1;  // point lookahead_min ahead on the plan (or the goal)
    for (size_t i = idx_; i < pts.size(); ++i)
      if (arc[i] >= la_min_) { near_i = i; break; }
    // 12/01: carrot hysteresis. The farthest straight-line point used to be searched from scratch every cycle, so in
    // tight spaces the carrot jumped between a far LOS point and the 0.6 m on-plan point (DRIVE_LOS ↔ DRIVE ↔
    // DRIVE_AVOID 76×/min on the 12/01 robot run) and w flipped with it. Now the last carrot is kept while it is still
    // reachable in a straight line and ahead of the robot; a new one is taken only when it is clearly farther along.
    size_t ci = near_i;
    bool los = false;
    if (use_los_ && near_i + 1 < pts.size()) {
      size_t far_i = pts.size() - 1;
      for (size_t i = near_i; i < pts.size(); ++i)
        if (arc[i] > la_max_) { far_i = i; break; }
      double next_s = arc[far_i] + 1.0;
      for (size_t i = far_i + 1; i-- > near_i + 1;) {
        if (arc[i] > next_s) continue;  // test every ~0.2 m of plan, far → near
        next_s = arc[i] - 0.2;
        if (lineClear(cm, fp, rx, ry, pts[i].x, pts[i].y)) { ci = i; los = true; break; }
      }
      if (have_carrot_) {
        const double dk = std::hypot(carrot_.x - rx, carrot_.y - ry);
        // closest plan index to the kept carrot (it is a plan point unless the plan changed)
        size_t ki = near_i;
        double kb = 1e18;
        for (size_t i = idx_; i < pts.size(); ++i) {
          const double dd = std::hypot(pts[i].x - carrot_.x, pts[i].y - carrot_.y);
          if (dd < kb) { kb = dd; ki = i; }
        }
        const bool kept_ok = kb < 0.25 && dk > la_min_ && ki > near_i && lineClear(cm, fp, rx, ry, pts[ki].x, pts[ki].y);
        if (kept_ok && (!los || arc[ci] < arc[ki] + carrot_switch_)) { ci = ki; los = true; }
      }
    }
    if (los) { carrot_ = pts[ci]; have_carrot_ = true; } else { have_carrot_ = false; }

    for (int attempt = 0; attempt < 2; ++attempt) {
      const P2 c = pts[ci];
      const double d = std::hypot(c.x - rx, c.y - ry);
      const double a = d > 0.02 ? norm(std::atan2(c.y - ry, c.x - rx) - ryaw) : 0.0;

      // ---- ROTATE in place when the carrot is far off the heading ----
      if (rotating_) {
        // 12/01: stop early by what the turn still adds during the response lag (min turn rate is 0.30 rad/s because of
        // the Tracer deadband, so without this the robot overshoots past rot_exit and turns back and forth)
        const double a_pred = rot_forced_ ? a : a - last_w_ * rot_latency_;
        if (std::fabs(a) < rot_exit_ || (last_v_ < 1e-3 && std::fabs(last_w_) > 1e-3 && a * last_w_ > 0 &&
                                         std::fabs(a_pred) < rot_exit_) ||
            (last_v_ < 1e-3 && a * last_w_ < 0 && std::fabs(a) < rot_start_)) {
          rotating_ = false;
          rot_forced_ = false;
        }
      } else if (std::fabs(a) > (last_v_ < 1e-3 ? rot_start_ : rot_enter_)) {
        rotating_ = true;
        rot_forced_ = false;
        rot_dir_ = a > 0 ? 1.0 : -1.0;
      }
      if (rotating_) {
        if (!rot_forced_ && std::fabs(a) < 2.6) rot_dir_ = a > 0 ? 1.0 : -1.0;  // near ±180° keep the side picked first
        bool can = rotationClear(cm, fp, rx, ry, ryaw, rot_dir_, std::min(std::fabs(a), 0.5));
        if (!can && rotationClear(cm, fp, rx, ry, ryaw, -rot_dir_, 0.5)) {
          // 12/01: the short way round is blocked by a corner → turn the long way (sticky until aligned)
          rot_dir_ = -rot_dir_;
          rot_forced_ = true;
          can = true;
        }
        if (can) {
          const double left = rot_forced_ ? 2.0 * M_PI - std::fabs(a) : std::fabs(a);
          cmd.angular.z = rot_dir_ * clamp(rot_gain_ * left, min_w_, max_w_);
          last_v_ = 0.0;
          last_w_ = cmd.angular.z;
          return report(los ? "ROTATE_LOS" : "ROTATE", d, a, 0, cmd.angular.z, rx, ry, c);
        }
        // cannot turn either way here (corner would hit)
        if (std::fabs(a) > M_PI / 2) {
          // 12/01: carrot behind → creeping forward with wiggles (30 s DRIVE_AVOID on the robot run) is replaced by a
          // short straight-ish move (back first: that is where the robot came from) to the nearest pose where it can turn.
          if (escape(cm, fp, rx, ry, ryaw, a, cmd)) {
            last_v_ = 0.0;  // treat as standstill: rotate as soon as possible
            last_w_ = cmd.angular.z;
            return report("ESCAPE", d, a, cmd.linear.x, cmd.angular.z, rx, ry, c);
          }
          rotating_ = false;
          rot_forced_ = false;
          last_v_ = 0.0;
          return fail("carrot behind and rotation blocked");
        }
        // carrot ahead-ish → try to arc forward towards it instead
      }

      // ---- DRIVE: pure pursuit ----
      const double L = clamp(d, la_min_, la_curv_);
      const double kappa = 2.0 * std::sin(clamp(a, -M_PI / 2, M_PI / 2)) / L;
      double v = max_v_;
      v = std::min(v, std::sqrt(2.0 * goal_decel_ * std::max(std::min(remaining, dg) - 0.5 * xy_tol_, 0.0)));
      if (std::fabs(kappa) * v > max_drive_w_) v = max_drive_w_ / std::fabs(kappa);
      v = std::max(v, min_v_);
      double w = clamp(v * kappa, -max_drive_w_, max_drive_w_);
      // 12/01: check the path the controller will actually drive (pursuit re-aims at the carrot every step)
      // instead of holding today's w for sim_time — a fixed arc swings off the plan and "hits" walls the robot
      // would never reach, which forced DRIVE_AVOID next to walls.
      double px = rx, py = ry, pth = ryaw;
      predict(px, py, pth);
      if (poseClear(cm, fp, px, py, pth, 0.0) && pursuitClear(cm, fp, px, py, pth, v, c, sim_time_)) {
        cmd.linear.x = v;
        cmd.angular.z = w / w_gain_;
        last_v_ = v;
        last_w_ = w;
        return report(los ? "DRIVE_LOS" : "DRIVE", d, a, v, w, rx, ry, c);
      }
      if (los && attempt == 0) {  // straight shortcut blocked after all → follow the plan itself
        ci = near_i;
        los = false;
        have_carrot_ = false;
        continue;
      }
      // slow arcs next to the wanted one; prefer the one closest to the last command (no left/right hopping)
      std::vector<double> cand;
      for (double dw : {0.0, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3}) cand.push_back(clamp(w + (a >= 0 ? dw : -dw), -0.3, 0.3));
      std::stable_sort(cand.begin(), cand.end(),
                       [&](double p, double q) { return std::fabs(p - last_w_) < std::fabs(q - last_w_); });
      for (double w2 : cand) {
        if (std::fabs(a) > M_PI / 2) break;  // never creep away from a carrot behind
        if (poseClear(cm, fp, px, py, pth, 0.0) && arcClear(cm, fp, px, py, pth, min_v_, w2, 1.0, margin_)) {
          cmd.linear.x = min_v_;
          cmd.angular.z = w2 / w_gain_;
          last_v_ = min_v_;
          last_w_ = w2;
          return report("DRIVE_AVOID", d, a, min_v_, w2, rx, ry, c);
        }
      }
      break;
    }
    rotating_ = false;
    rot_forced_ = false;
    last_v_ = 0.0;
    last_w_ = 0.0;
    return fail("path ahead blocked");
  }

 private:
  // footprint (grown by margin) at (x, y, th) free of lethal cells? off the local costmap counts as blocked
  bool poseClear(costmap_2d::Costmap2D* cm, const std::vector<geometry_msgs::Point>& fp, double x, double y, double th,
                 double margin) const {
    const double c = std::cos(th), s = std::sin(th);
    std::vector<costmap_2d::MapLocation> poly, cells;
    poly.reserve(fp.size());
    for (const auto& p : fp) {
      const double px = p.x + (p.x > 0 ? margin : -margin), py = p.y + (p.y > 0 ? margin : -margin);
      costmap_2d::MapLocation m;
      if (!cm->worldToMap(x + c * px - s * py, y + s * px + c * py, m.x, m.y)) return false;
      poly.push_back(m);
    }
    if (poly.size() < 3) {  // no footprint configured → centre cell only
      unsigned int mx, my;
      return cm->worldToMap(x, y, mx, my) && cm->getCost(mx, my) < costmap_2d::INSCRIBED_INFLATED_OBSTACLE;
    }
    cm->convexFillCells(poly, cells);
    for (const auto& m : cells)
      if (cm->getCost(m.x, m.y) >= costmap_2d::LETHAL_OBSTACLE) return false;
    return true;
  }
  bool lineClear(costmap_2d::Costmap2D* cm, const std::vector<geometry_msgs::Point>& fp, double x0, double y0, double x1,
                 double y1) const {
    const double d = std::hypot(x1 - x0, y1 - y0), th = std::atan2(y1 - y0, x1 - x0);
    const int n = std::max(1, static_cast<int>(std::ceil(d / cm->getResolution())));
    for (int k = 0; k <= n; ++k)
      if (!poseClear(cm, fp, x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n, th, los_margin_)) return false;
    return true;
  }
  bool rotationClear(costmap_2d::Costmap2D* cm, const std::vector<geometry_msgs::Point>& fp, double x, double y, double th,
                     double dir, double span) const {
    for (double a = 0.1; a < span + 0.1; a += 0.1)
      if (!poseClear(cm, fp, x, y, th + dir * a, 0.0)) return false;
    return true;
  }
  bool arcClear(costmap_2d::Costmap2D* cm, const std::vector<geometry_msgs::Point>& fp, double x, double y, double th,
                double v, double w, double T, double margin = 0.0) const {
    const double dt = std::max(0.02, cm->getResolution() / std::max(std::fabs(v), 0.05));
    for (double t = dt; t <= T + 1e-6; t += dt) {
      x += v * std::cos(th) * dt;
      y += v * std::sin(th) * dt;
      th += w * dt;
      if (!poseClear(cm, fp, x, y, th, margin)) return false;
    }
    return true;
  }
  // where the commands already sent take the robot before a new one acts (latency), as (x, y, th)
  void predict(double& x, double& y, double& th) const {
    const double dt = 0.02;
    for (double t = dt; t <= latency_ + 1e-6; t += dt) {
      x += last_v_ * std::cos(th) * dt;
      y += last_v_ * std::sin(th) * dt;
      th += last_w_ * dt;
    }
  }

  // escape from a spot where the robot cannot turn: try short constant arcs (reverse first, then forward), pick the
  // shortest one that ends at a pose where turning towards the carrot is clear. Keeps the chosen move for its
  // duration so it does not hop between candidates.
  bool escape(costmap_2d::Costmap2D* cm, const std::vector<geometry_msgs::Point>& fp, double x, double y, double th,
              double a, geometry_msgs::Twist& cmd) {
    const ros::Time now = ros::Time::now();
    if (now < escape_until_ && arcClear(cm, fp, x, y, th, escape_v_, escape_w_, 0.3)) {
      cmd.linear.x = escape_v_;
      cmd.angular.z = escape_w_;
      return true;
    }
    const double turn = a > 0 ? 1.0 : -1.0;
    for (double T : {0.5, 1.0, 1.5, 2.0, 3.0}) {
      for (double v : {-min_v_, min_v_}) {
        for (double w : {0.0, 0.15, -0.15, 0.3, -0.3}) {
          if (!arcClear(cm, fp, x, y, th, v, w, T)) continue;
          // end pose of the arc
          double ex = x, ey = y, eth = th;
          const double dt = 0.02;
          for (double t = dt; t <= T + 1e-6; t += dt) {
            ex += v * std::cos(eth) * dt;
            ey += v * std::sin(eth) * dt;
            eth += w * dt;
          }
          if (rotationClear(cm, fp, ex, ey, eth, turn, 0.5) || rotationClear(cm, fp, ex, ey, eth, -turn, 0.5)) {
            escape_v_ = v;
            escape_w_ = w;
            escape_until_ = now + ros::Duration(T);
            cmd.linear.x = v;
            cmd.angular.z = w;
            ROS_INFO("[PURSUIT] escape: cannot turn here → %s %.2f m (w %.2f) to a spot where it can",
                     v < 0 ? "reverse" : "forward", std::fabs(v) * T, w);
            return true;
          }
        }
      }
    }
    return false;
  }

  // closed-loop rollout: pure pursuit re-aimed at the (fixed) carrot every step, same gains as the real command
  bool pursuitClear(costmap_2d::Costmap2D* cm, const std::vector<geometry_msgs::Point>& fp, double x, double y,
                    double th, double v, const P2& c, double T) const {
    const double dt = std::max(0.02, cm->getResolution() / std::max(std::fabs(v), 0.05));
    for (double t = dt; t <= T + 1e-6; t += dt) {
      const double d = std::hypot(c.x - x, c.y - y);
      if (d < 0.05) break;  // reached the carrot inside the horizon
      const double a = norm(std::atan2(c.y - y, c.x - x) - th);
      const double k = 2.0 * std::sin(clamp(a, -M_PI / 2, M_PI / 2)) / clamp(d, la_min_, la_curv_);
      const double w = clamp(v * k, -max_drive_w_, max_drive_w_);
      x += v * std::cos(th) * dt;
      y += v * std::sin(th) * dt;
      th += w * dt;
      if (!poseClear(cm, fp, x, y, th, margin_)) return false;
    }
    return true;
  }

  bool fail(const std::string& why) {
    ROS_WARN_THROTTLE(2.0, "[PURSUIT] no command: %s", why.c_str());
    std_msgs::String s;
    s.data = "FAIL " + why;
    state_pub_.publish(s);
    return false;
  }
  bool report(const char* st, double d, double a, double v, double w, double rx, double ry, const P2& c) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s d=%.2f a=%.3f v=%.3f w=%.3f", st, d, a, v, w);
    std_msgs::String s;
    s.data = buf;
    state_pub_.publish(s);
    nav_msgs::Path p;
    p.header.frame_id = global_frame_;
    p.header.stamp = ros::Time::now();
    p.poses.resize(2);
    p.poses[0].header = p.poses[1].header = p.header;
    p.poses[0].pose.position.x = rx;
    p.poses[0].pose.position.y = ry;
    p.poses[1].pose.position.x = c.x;
    p.poses[1].pose.position.y = c.y;
    p.poses[0].pose.orientation.w = p.poses[1].pose.orientation.w = 1.0;
    local_pub_.publish(p);
    return true;
  }
  void publishPlan(const std::vector<P2>& pts) {
    if (plan_pub_.getNumSubscribers() == 0) return;
    nav_msgs::Path p;
    p.header.frame_id = global_frame_;
    p.header.stamp = ros::Time::now();
    for (size_t i = idx_; i < pts.size(); ++i) {
      geometry_msgs::PoseStamped ps;
      ps.header = p.header;
      ps.pose.position.x = pts[i].x;
      ps.pose.position.y = pts[i].y;
      ps.pose.orientation.w = 1.0;
      p.poses.push_back(ps);
    }
    plan_pub_.publish(p);
  }

  bool initialized_ = false;
  tf2_ros::Buffer* tf_ = nullptr;
  costmap_2d::Costmap2DROS* costmap_ros_ = nullptr;
  std::string global_frame_;
  ros::Publisher plan_pub_, local_pub_, state_pub_;

  std::vector<geometry_msgs::PoseStamped> plan_;
  size_t idx_ = 0;
  bool xy_latched_ = false, reached_ = false, rotating_ = false, rot_forced_ = false, have_carrot_ = false;
  int settle_ = 0;
  double rot_dir_ = 1.0, last_v_ = 0.0, last_w_ = 0.0, carrot_switch_ = 0.5;
  double margin_ = 0.05, latency_ = 0.5, w_gain_ = 1.2, rot_latency_ = 0.4;
  P2 carrot_{0.0, 0.0};
  bool goal_rot_forced_ = false;
  double goal_rot_dir_ = 1.0, escape_v_ = 0.0, escape_w_ = 0.0;
  ros::Time escape_until_;

  double max_v_, min_v_, max_w_, min_w_, rot_gain_, max_drive_w_;
  double la_min_, la_max_, la_curv_, los_margin_;
  bool use_los_;
  double rot_start_, rot_enter_, rot_exit_, xy_tol_, yaw_tol_, goal_decel_, sim_time_, prune_window_;
};

}  // namespace pursuit_local_planner

PLUGINLIB_EXPORT_CLASS(pursuit_local_planner::PursuitPlannerROS, nav_core::BaseLocalPlanner)

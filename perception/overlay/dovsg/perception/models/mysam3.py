"""
mysam3.py
=========
MySAM3: SAM 3 (Segment Anything with Concepts) 기반 세그멘테이션 모델 래퍼.

MyGroundingDINOSAM2와 동일한 인터페이스를 제공하면서,
GroundingDINO + SAM2의 2-stage 파이프라인을 SAM3의 1-stage로 대체.

SAM3 API 참고: https://github.com/facebookresearch/sam3
"""

import numpy as np
import torch
import torchvision
from PIL import Image
import cv2
import supervision as sv
from supervision.draw.color import Color, ColorPalette
from typing import List, Optional, Union
import dataclasses

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model import box_ops
from sam3.model.data_misc import FindStage, interpolate


class MySAM3:
    """
    SAM3 기반 텍스트-프롬프트 세그멘테이션 래퍼 클래스.

    MyGroundingDINOSAM2와 동일한 인터페이스를 제공하므로,
    ram_groundingdino_sam2_clip_semantic_memory.py에서
    MyGroundingDINOSAM2를 MySAM3로 드롭인 교체 가능.

    핵심 차이점:
      - GroundingDINO(텍스트 → 박스) + SAM2(박스 → 마스크): 2-stage
      - SAM3(텍스트 → 박스 + 마스크 동시): 1-stage

    Args:
        score_threshold: SAM3 출력 score 필터링 임계값 (기본: 0.5)
        nms_threshold:   NMS IoU 임계값 (기본: 0.5)
        device:          추론 디바이스 (기본: "cuda")
        sam3_checkpoint: SAM3 체크포인트 경로.
                         None이면 HuggingFace에서 자동 다운로드.
                         (사전에 `hf auth login` 필요)
        prompt_batch_size: 한 번의 forward에 넣을 텍스트 프롬프트 수.
                         프롬프트당 grounding 메모리 ~1.7GB (Orin, fp32). None이면 전 클래스를 한 번에 처리.
                         2면 피크 메모리가 기존(클래스별 호출)과 거의 같고, 4는 ~3% 더 빠르지만 +3.3GB
    """

    def __init__(
        self,
        score_threshold: float = 0.5,
        nms_threshold: float = 0.5,
        device: str = "cuda",
        sam3_checkpoint: str = None,
        prompt_batch_size: Optional[int] = 2,
    ):
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.device = device
        self.prompt_batch_size = prompt_batch_size
        # 클래스 이름 → forward_text 결과. 클래스 목록이 고정이라 이미지마다 다시 인코딩할 필요 없음
        self._text_cache = {}

        print("🔥 Loading SAM3 model...")
        if sam3_checkpoint is not None:
            # 로컬 체크포인트 사용: HF 다운로드 완전 비활성화
            model = build_sam3_image_model(
                checkpoint_path=sam3_checkpoint,
                load_from_HF=False,
                device=device,
            )
        else:
            # HuggingFace에서 자동 다운로드 (hf auth login 필요)
            model = build_sam3_image_model(device=device)

        self.model = model
        self.processor = Sam3Processor(model)
        print("✅ SAM3 model loaded.")

    @torch.inference_mode()
    def _get_text_outputs(self, classes: List[str]) -> dict:
        """
        classes 순서대로 text feature를 배치 차원으로 이어 붙여 반환.
        처음 보는 클래스만 인코딩해 캐시에 저장한다. 프롬프트를 하나씩 인코딩하므로
        (context_length 고정 패딩 + causal text encoder) 기존 클래스별 호출과 결과가 같다.
        """
        for class_name in classes:
            if class_name not in self._text_cache:
                self._text_cache[class_name] = self.model.backbone.forward_text(
                    [class_name], device=self.device
                )
        cached = [self._text_cache[c] for c in classes]
        return {
            "language_features": torch.cat([t["language_features"] for t in cached], dim=1),
            "language_mask": torch.cat([t["language_mask"] for t in cached], dim=0),
            "language_embeds": torch.cat([t["language_embeds"] for t in cached], dim=1),
        }

    @torch.inference_mode()
    def _predict_prompt_batch(self, state: dict, text_outputs: dict, start: int, end: int):
        """
        한 이미지에 대해 classes[start:end] 프롬프트를 하나의 배치로 grounding.
        후처리는 Sam3Processor._forward_grounding과 동일하며, 프롬프트 인덱스를 함께 반환.
        """
        n = end - start
        backbone_out = dict(state["backbone_out"])  # 이미지 feature는 공유, text만 교체
        backbone_out["language_features"] = text_outputs["language_features"][:, start:end]
        backbone_out["language_mask"] = text_outputs["language_mask"][start:end]
        backbone_out["language_embeds"] = text_outputs["language_embeds"][:, start:end]

        # 모든 프롬프트가 같은 이미지(0번)를 보고, i번째 프롬프트는 i번째 text를 사용
        find_input = FindStage(
            img_ids=torch.zeros(n, device=self.device, dtype=torch.long),
            text_ids=torch.arange(n, device=self.device, dtype=torch.long),
            input_boxes=None,
            input_boxes_mask=None,
            input_boxes_label=None,
            input_points=None,
            input_points_mask=None,
        )
        outputs = self.model.forward_grounding(
            backbone_out=backbone_out,
            find_input=find_input,
            geometric_prompt=self.model._get_dummy_prompt(num_prompts=n),
            find_target=None,
        )

        out_probs = outputs["pred_logits"].sigmoid()
        presence_score = outputs["presence_logit_dec"].sigmoid().unsqueeze(1)
        out_probs = (out_probs * presence_score).squeeze(-1)  # (n, num_queries)

        keep = out_probs > self.processor.confidence_threshold
        prompt_idx = keep.nonzero(as_tuple=True)[0]  # 행 우선 순서 = 기존 클래스별 루프 순서
        out_probs = out_probs[keep]
        out_masks = outputs["pred_masks"][keep]
        out_bbox = outputs["pred_boxes"][keep]

        img_h = state["original_height"]
        img_w = state["original_width"]
        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        scale_fct = torch.tensor([img_w, img_h, img_w, img_h]).to(self.device)
        boxes = boxes * scale_fct[None, :]

        out_masks = interpolate(
            out_masks.unsqueeze(1),
            (img_h, img_w),
            mode="bilinear",
            align_corners=False,
        ).sigmoid()
        masks = out_masks[:, 0] > 0.5

        return (
            masks.cpu().numpy(),
            boxes.cpu().numpy(),
            out_probs.cpu().numpy(),
            (prompt_idx + start).cpu().numpy().astype(np.int32),
        )

    def run(self, image: np.ndarray, classes: List[str]) -> sv.Detections:
        """
        텍스트 클래스 목록을 받아 세그멘테이션 결과를 반환.

        MyGroundingDINOSAM2.run()과 동일한 시그니처.

        Args:
            image:   RGB numpy array (H, W, 3), uint8
            classes: 탐지할 클래스 이름 목록 예: ["red cup", "laptop"]

        Returns:
            sv.Detections with fields:
              - xyxy:       (N, 4) float array
              - confidence: (N,)   float array
              - class_id:   (N,)   int array
              - mask:       (N, H, W) bool array
        """
        if not classes:
            return sv.Detections.empty()

        # SAM3는 PIL Image를 입력으로 받음
        image_pil = Image.fromarray(image)
        h, w = image.shape[:2]

        inference_state = self.processor.set_image(image_pil)
        text_outputs = self._get_text_outputs(classes)

        all_xyxy = []
        all_scores = []
        all_class_ids = []
        all_masks = []

        # 클래스별 반복 호출 대신 프롬프트 여러 개를 한 배치로 처리
        batch_size = self.prompt_batch_size or len(classes)
        for start in range(0, len(classes), batch_size):
            end = min(start + batch_size, len(classes))
            try:
                masks, boxes, scores, class_ids = self._predict_prompt_batch(
                    inference_state, text_outputs, start, end
                )
            except Exception as e:
                print(f"  [MySAM3] Warning: SAM3 failed for prompts {classes[start:end]}: {e}")
                continue

            if len(scores) == 0:
                continue

            # Score threshold 필터링
            keep = scores >= self.score_threshold
            if not np.any(keep):
                continue

            masks     = masks[keep]
            boxes     = boxes[keep]
            scores    = scores[keep]
            class_ids = class_ids[keep]

            # box 크기 클리핑 (이미지 경계 밖으로 나가지 않도록)
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)

            all_xyxy.append(boxes)
            all_scores.append(scores)
            all_class_ids.append(class_ids)
            all_masks.append(masks)

        # 결과가 하나도 없으면 빈 Detections 반환
        if not all_xyxy:
            return sv.Detections(
                xyxy=np.empty((0, 4), dtype=np.float32),
                confidence=np.empty(0, dtype=np.float32),
                class_id=np.empty(0, dtype=np.int32),
                mask=np.empty((0, h, w), dtype=bool),
            )

        xyxy      = np.concatenate(all_xyxy,      axis=0)
        scores    = np.concatenate(all_scores,    axis=0)
        class_ids = np.concatenate(all_class_ids, axis=0)
        masks     = np.concatenate(all_masks,     axis=0)

        # NMS (클래스 무관 global NMS)
        if len(xyxy) > 1:
            nms_idx = torchvision.ops.nms(
                torch.from_numpy(xyxy.astype(np.float32)),
                torch.from_numpy(scores.astype(np.float32)),
                self.nms_threshold
            ).numpy().tolist()
            xyxy      = xyxy[nms_idx]
            scores    = scores[nms_idx]
            class_ids = class_ids[nms_idx]
            masks     = masks[nms_idx]

        detections = sv.Detections(
            xyxy=xyxy,
            confidence=scores,
            class_id=class_ids,
            mask=masks,
        )

        return detections

    def vis_result(
        self,
        image: np.ndarray,
        detections: sv.Detections,
        classes: List[str],
        color: Union[Color, ColorPalette] = ColorPalette.DEFAULT,
        instance_random_color: bool = False,
        draw_bbox: bool = True,
    ):
        """
        검출 결과를 이미지에 시각화.
        MyGroundingDINOSAM2.vis_result()와 동일한 시그니처 및 동작.
        """
        box_annotator   = sv.BoxAnnotator(color=color)
        label_annotator = sv.LabelAnnotator(
            color=color,
            text_scale=0.3,
            text_thickness=1,
            text_padding=2
        )
        mask_annotator  = sv.MaskAnnotator(color=color)

        labels = []
        if hasattr(detections, 'confidence') and hasattr(detections, 'class_id'):
            confidences = detections.confidence
            class_ids   = detections.class_id
            if confidences is not None and class_ids is not None:
                labels = [
                    f"{classes[class_id]} {confidence:0.2f}"
                    for confidence, class_id in zip(confidences, class_ids)
                ]
            elif class_ids is not None:
                labels = [f"{classes[class_id]}" for class_id in class_ids]
        else:
            print("Detections object does not have 'confidence' or 'class_id' attributes.")

        if instance_random_color:
            detections = dataclasses.replace(detections)
            detections.class_id = np.arange(len(detections))

        annotated_image = image.copy()
        annotated_image = mask_annotator.annotate(scene=annotated_image, detections=detections)

        if draw_bbox:
            annotated_image = box_annotator.annotate(
                scene=annotated_image,
                detections=detections
            )
            annotated_image = label_annotator.annotate(
                scene=annotated_image,
                detections=detections,
                labels=labels
            )

        return annotated_image, labels

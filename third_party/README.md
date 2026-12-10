# Third-party code

Upstream repos are not vendored. Fetch them with
[vcstool](https://github.com/dirk-thomas/vcstool) and apply the patches:

```bash
vcs import < third_party/upstream.repos
git -C ros/ugv_sdk apply ../../third_party/patches/ugv_sdk-asio-1.30.patch
git -C perception/third_party/GroundingDINO apply ../../../third_party/patches/groundingdino-torch2.9.patch
```

| Patch | Why |
|---|---|
| `ugv_sdk-asio-1.30.patch` | `io_context::reset/post` were removed in asio 1.30 (conda-forge) |
| `groundingdino-torch2.9.patch` | `Tensor::type()` dispatch no longer compiles with torch 2.9 |

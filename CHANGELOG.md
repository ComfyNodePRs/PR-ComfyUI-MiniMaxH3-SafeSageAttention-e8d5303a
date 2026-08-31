# Changelog

## 0.1.0

- Add the isolated `LiaowuMiniMaxH3SafeSageAttentionPatch` node.
- Guard SM89 FP8 V quantization against uint32 input-offset overflow.
- Reject padded FP8 geometries that cannot be represented safely.
- Preserve KJNodes' Q/K release order and leave its global runtime unchanged.
- Add CPU/meta boundary, materialization, registration and call-path tests.
- Add a sanitized, minimal importable MODEL-chain workflow example.
- Validate 720P and 1080P cold starts on RTX 4090 against clean KJNodes commit `3f200542`.

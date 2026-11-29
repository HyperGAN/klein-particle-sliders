# FLUX.2 Klein PG 0.9.5 adapter merges

Install this supplemental package inside the original FLUX.2 Klein PG 0.9.5 inference environment (`klein_sliders`, Particle Sliders core 0.14.1). The [original product revision](https://github.com/HyperGAN/klein-particle-sliders/tree/8308d9ce87590b9c79521c4ad6e3193095f5b80c) supplies the exact native runtime and initializer used by the trained files. It accepts the native inference-v2 RAW exports for the pinned model, factory and branch protocol.

```sh
python -m pip install ./merge-pg095
particle-slider-merge --model flux-2-klein-pg095 --slider first.pt 0.7 --slider second.pt -0.25 --out merged.safetensors
```

The output contains the original RAW packets. Each native projection evaluates its sources independently and applies the stored signed weights. Use the provider's `merge.open_inference` with the same local model options used by the original factory. The resulting session accepts the original response and render calls and the original global strength range.

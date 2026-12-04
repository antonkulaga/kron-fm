# Trust register

| Source | Standing | Threat model and control | Decided |
|---|---|---|---|
| `github.com/maxxu05/pulseppg` at `716eaf9cf966e8f76436f2263872ef38b1f90166` | **build-for-evaluation** | Pulse-PPG weights load only through its code; plain setuptools build, no hooks (read 2026-11-12); network only for its Zenodo weights; scratch folder, inference only, nothing copied into kron-fm | Anton Kulaga, 2026-11-12 |
| `github.com/weberlab-hhu/Helixer` at `v0.3.8`, run as its authors' image `docker.io/gglyptodon/helixer-docker:helixer_v0.3.8_cuda_12.2.2-cudnn8` at `sha256:2afcbbe92a9f33e6446f153ba72067789aa0de6ad123307dcbce8a2fadc1dd85` | **build-for-evaluation** | Gene-finder baseline for the annotation benchmark; inference only, through apptainer, in a scratch folder, nothing copied into kron-fm; network only for the image and its published models (vertebrate_v0.3_m_0080, invertebrate_v0.3_m_0100). Version and digest are the current release, chosen by the builder; Anton named the tool | Anton Kulaga, 2026-12-04 ("Install", #kron-fm > human decisions, 646813411) |

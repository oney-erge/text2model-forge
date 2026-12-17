# SkinTokens for plan W6

SkinTokens (VAST-AI Research, MIT code and weights) at commit `273b691d35989d71cd17ff2895fdc735097b92d1`, in WSL:

```
mkdir -p ~/forge-providers && cd ~/forge-providers
git clone https://github.com/VAST-AI-Research/SkinTokens && cd SkinTokens && git checkout 273b691d35989d71cd17ff2895fdc735097b92d1
conda create -y -n skintokens --override-channels -c conda-forge python=3.11 && conda activate skintokens
pip install -r <this folder>/requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
python download.py --model
sudo apt-get install -y libx11-6 libxi6 libxxf86vm1 libxrender1 libgl1 libegl1 libsm6 libxkbcommon0 libxfixes3
python <gpu-safety>/install.py          # on Windows: puts the GPU safety hook in the new environment
```

Three things its own instructions leave out, found on 16 December: `scipy` is needed; its requirements have no upper bounds,
and transformers 5 and diffusers 0.43 break it (the lock holds transformers 4.57.1 and diffusers 0.35.2); and flash-attention
has no build here, which `flash_attn_interface.py` and `sitecustomize.py` answer (see their notes). Run it with `run.sh`.

# Environment setup.
#
# IMPORTANT - Blackwell GPU compatibility.
# On an RTX 50-series card (Blackwell, compute capability sm_120), PyTorch
# wheels built against CUDA 12.1 or earlier do NOT ship sm_120 kernels, and
# will fail at the first CUDA op with:
#     "no kernel image is available for execution on the device"
# You need a cu128 (or newer) build. This is the single most likely reason a
# working server setup fails to reproduce on a Blackwell machine - the server
# was almost certainly an older architecture (H100 is sm_90).
#
# Verify after install with the check at the bottom; if `torch.cuda.get_arch_list()`
# does not contain your GPU's architecture, the wheel is wrong regardless of
# what `torch.cuda.is_available()` says.
#
# Usage (run from the repo root, one level above scripts\):
#   .\scripts\setup_env.ps1

$ErrorActionPreference = "Stop"
$envName = "nie-gat"

Write-Host "Creating conda env '$envName' (Python 3.11)..." -ForegroundColor Cyan
conda create -y -n $envName python=3.11
conda activate $envName

Write-Host "`nInstalling PyTorch with CUDA 12.8 (Blackwell/sm_120)..." -ForegroundColor Cyan
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

Write-Host "`nInstalling PyTorch Geometric..." -ForegroundColor Cyan
pip install torch_geometric

Write-Host "`nInstalling the rest..." -ForegroundColor Cyan
pip install `
    pytorch-lightning `
    torchmetrics `
    "hydra-core>=1.3" `
    omegaconf `
    pandas `
    "numpy>=2.0" `
    scikit-learn `
    scipy `
    pyyaml `
    tqdm `
    tensorboard

# Only needed to rebuild the preprocessing caches from raw sources.
# rdkit and openbabel are imported by utils/process_bindingDB.py; biopython by
# its FASTA reader. Skip these if you are using a shipped cache\.
Write-Host "`nInstalling preprocessing deps (rdkit, biopython)..." -ForegroundColor Cyan
pip install rdkit biopython
Write-Host "NOTE: utils/process_bindingDB.py also imports openbabel (pybel)," -ForegroundColor Yellow
Write-Host "      which pip cannot install on Windows. If BindingDB preprocessing" -ForegroundColor Yellow
Write-Host "      fails on that import, run: conda install -c conda-forge openbabel" -ForegroundColor Yellow

# Expects the DCGAT-DTI upstream repo (with data.zip unpacked) placed at the
# root of this repo, as a sibling of Codes\ - see README.md. The shipped
# data/serialized/*.pt files were pickled with numpy 2.x: loading them under
# numpy 1.x fails with "No module named 'numpy._core'", which looks like a
# corrupt file but is only a version mismatch - hence numpy>=2 above.
Write-Host "`nChecking the serialized features load..." -ForegroundColor Cyan
python -c @"
import torch, glob, os
d = os.path.join('DCGAT-DTI', 'data', 'serialized')
if not os.path.isdir(d):
    print(f'  SKIP  {d} not found yet - place the DCGAT-DTI repo at the root of this repo first')
else:
    for f in sorted(glob.glob(os.path.join(d, '*.pt'))):
        try:
            X = torch.load(f, weights_only=False)
            print('  ok  ', os.path.basename(f), tuple(X.shape))
        except Exception as e:
            print('  FAIL', os.path.basename(f), type(e).__name__, e)
"@

Write-Host "`n--- Verification ---" -ForegroundColor Green
python -c @"
import torch
print('torch          ', torch.__version__)
print('cuda available ', torch.cuda.is_available())
print('cuda version   ', torch.version.cuda)
print('arch list      ', torch.cuda.get_arch_list() if torch.cuda.is_available() else 'n/a')
if torch.cuda.is_available():
    print('device         ', torch.cuda.get_device_name(0))
    cap = torch.cuda.get_device_capability(0)
    print('capability     ', 'sm_%d%d' % cap)
    if 'sm_%d%d' % cap not in torch.cuda.get_arch_list():
        print('\n*** WRONG WHEEL: this torch build has no kernels for your GPU.')
        print('*** Reinstall with --index-url https://download.pytorch.org/whl/cu128')
    else:
        x = torch.randn(1000, 1000, device='cuda')
        print('matmul smoke test', (x @ x).sum().item() != 0)
import torch_geometric; print('torch_geometric', torch_geometric.__version__)
import pytorch_lightning as pl; print('lightning      ', pl.__version__)
"@

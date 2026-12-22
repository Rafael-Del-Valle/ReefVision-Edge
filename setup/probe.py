"""Functional startup probes for locally installed runtimes."""
from pathlib import Path
import sys
import os
import subprocess
import json

def check():
    role=sys.argv[1]
    product=(Path(__file__).resolve().parent/'product.txt').read_text('utf8').strip()
    import numpy as np
    import cv2
    if not cv2.videoio_registry.hasBackend(cv2.CAP_FFMPEG):
        raise RuntimeError('OpenCV video plugin unavailable')
    data=dict(profile=role,application=product,opencv=cv2.__version__)
    if product=='ReefVision-Edge' and role!='converter':
        import backend_entry
        import openpyxl
        import onnxruntime as rt
        from reefvision_edge.compute import preload_nvidia_runtime
        preload_nvidia_runtime()
        provider='CUDAExecutionProvider' if role=='cuda' else 'CPUExecutionProvider'
        if provider not in rt.get_available_providers():
            raise RuntimeError('Requested ONNX Runtime provider unavailable')
        opts=rt.SessionOptions()
        opts.intra_op_num_threads=1
        opts.inter_op_num_threads=1
        if role=='cuda':
            opts.add_session_config_entry('session.disable_cpu_ep_fallback','1')
        graph=bytes.fromhex((Path(__file__).parent/'probe.hex').read_text('ascii'))
        session=rt.InferenceSession(graph,providers=[provider],sess_options=opts)
        if session.get_providers()[0]!=provider:
            raise RuntimeError('Requested provider failed to initialize')
        result=session.run(None,{'x':np.array([1.,2.,3.],np.float32)})[0]
        if not np.array_equal(result,[2.,4.,6.]):
            raise RuntimeError('Unexpected ONNX result')
        data['device']=provider
    else:
        import torch
        if product=='ReefVision':
            import reefvision.desktop, imageio_ffmpeg, ultralytics, torchvision
            exe=imageio_ffmpeg.get_ffmpeg_exe()
            check=subprocess.check_output([exe,'-hide_banner','-encoders'],creationflags=0x08000000)
            if b'libx264' not in check:
                raise RuntimeError('H.264 encoder not found')
            data['ffmpeg']=imageio_ffmpeg.get_ffmpeg_version()
        elif role=='converter':
            import onnx, ultralytics, reefvision_edge.converter_worker
        else:
            import synthesis.server, synthesis._denovo_torch, synthesis.onnx_adapter
        if role=='cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA unavailable in this runtime')
            torch.backends.cudnn.allow_tf32=False
            torch.backends.cuda.matmul.allow_tf32=False
            data['gpu']=torch.cuda.get_device_name(0)
        device='cuda:0' if role=='cuda' else 'cpu'
        x=torch.ones((1,1,8,8),device=device,requires_grad=True)
        y=torch.nn.functional.conv2d(x,torch.ones((1,1,3,3),device=device))
        y.sum().backward()
        if y.sum().item()!=324 or x.grad.sum().item()!=324:
            raise RuntimeError('Unexpected tensor result')
        data.update(torch=torch.__version__,device=str(y.device))
    print(json.dumps(data),flush=True)
if __name__=='__main__':
    check()

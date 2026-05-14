"""
Convenience copy at old path — real script is in ml/train_model.py
"""
import subprocess, sys, os
real = os.path.join(os.path.dirname(__file__), "..", "ml", "train_model.py")
subprocess.run([sys.executable, real], check=True)

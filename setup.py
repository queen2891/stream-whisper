from setuptools import setup, find_packages

setup(
    name="stream-whisper",
    version="0.2.0",
    packages=find_packages(),
    install_requires=[
        "faster-whisper>=0.10.0",
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "silero-vad>=4.0.0",
        "websockets>=11.0",
        "pydantic>=2.0",
        "PyYAML>=6.0",
        "numpy>=1.24",
        "soundfile>=0.12",
        "click>=8.0",
    ],
    entry_points={
        "console_scripts": [
            "stream-whisper=stream_whisper.cli:main",
        ],
    },
    python_requires=">=3.9",
    author="Wei-Ting Chen",
    description="Real-time streaming ASR built on Whisper with VAD-based chunking",
    license="MIT",
)

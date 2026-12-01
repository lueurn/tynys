# Tynys for the CODA TB DREAM Challenge continuous benchmarking.
# Build from the REPOSITORY ROOT (so the tynys package and the models are copied):
#   docker build -f docker/coda/Dockerfile -t tynys-coda .
#   docker run --rm -v $PWD/test_input:/input -v $PWD/test_output:/output tynys-coda
FROM python:3.12-slim

WORKDIR /tynys
RUN pip install --no-cache-dir numpy==2.2.6 pandas==2.2.3 soundfile==0.13.1 onnxruntime==1.22.0

COPY tynys/__init__.py tynys/config.py tynys/audio.py tynys/segment.py tynys/pipeline.py tynys/
COPY app/models/ models/
COPY docker/coda/run_model.py run_model.py

# The challenge runs the container with /input and /output mounted.
ENTRYPOINT ["python", "run_model.py", "--input", "/input", "--output", "/output"]

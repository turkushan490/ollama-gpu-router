# Ollama with ollama-gpu-router built in: pull this image instead of ollama/ollama.
FROM --platform=$BUILDPLATFORM golang:1.24-alpine AS build
ARG TARGETOS TARGETARCH
WORKDIR /src
COPY go.mod main.go ./
RUN CGO_ENABLED=0 GOOS=$TARGETOS GOARCH=$TARGETARCH go build -trimpath -ldflags=-s -o /ollama-gpu-router .

FROM ollama/ollama:latest
COPY --from=build /ollama-gpu-router /usr/local/bin/ollama-gpu-router
# Routes in order of preference: GPU numbers from nvidia-smi (or GPU UUIDs) and "cpu".
# Empty = every GPU in nvidia-smi order, then the CPU.
ENV OLLAMA_ROUTES=""
EXPOSE 11434
ENTRYPOINT ["/usr/local/bin/ollama-gpu-router"]
CMD []

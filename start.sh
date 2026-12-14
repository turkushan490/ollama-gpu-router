#!/bin/sh
# Entrypoint for the ollama/ollama container.
# Starts one Ollama per GPU on localhost and the router on the public port.
# If the GPUs cannot be found it falls back to plain "ollama serve".
#
#   ROUTER_FAST_GPU   part of the fast GPU's name   (default: first GPU)
#   ROUTER_SLOW_GPU   part of the fallback GPU's name (default: second GPU)
#   ROUTER_ARGS       extra router flags, e.g. "-stable 15 -slow-max-gb 6"

DIR=$(cd "$(dirname "$0")" && pwd)
PUBLIC=${OLLAMA_HOST:-0.0.0.0:11434}

pick() { # $1 = name part, $2 = fallback line number
	if [ -n "$1" ]; then
		nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep -i -- "$1" | head -1
	else
		nvidia-smi --query-gpu=name,uuid --format=csv,noheader | sed -n "${2}p"
	fi
}
FAST=$(pick "$ROUTER_FAST_GPU" 1)
SLOW=$(pick "$ROUTER_SLOW_GPU" 2)
FAST_UUID=${FAST##*, }
SLOW_UUID=${SLOW##*, }

if [ -z "$FAST_UUID" ] || [ -z "$SLOW_UUID" ] || [ "$FAST_UUID" = "$SLOW_UUID" ] || [ ! -x "$DIR/ollama-gpu-router" ]; then
	echo "ollama-gpu-router: two GPUs or router binary not found, running plain ollama"
	exec /bin/ollama serve
fi

serve() { # $1 = port, $2 = GPU uuid
	while :; do
		OLLAMA_HOST=127.0.0.1:$1 CUDA_VISIBLE_DEVICES=$2 /bin/ollama serve
		echo "ollama on port $1 stopped, restarting in 2 s"
		sleep 2
	done
}
serve 11435 "$FAST_UUID" &
serve 11436 "$SLOW_UUID" &

exec "$DIR/ollama-gpu-router" -listen "$PUBLIC" \
	-fast http://127.0.0.1:11435 -slow http://127.0.0.1:11436 \
	-fast-gpu "$FAST_UUID" -fast-name "${FAST%%, *}" -slow-name "${SLOW%%, *}" $ROUTER_ARGS

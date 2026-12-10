#!/bin/sh
# Serves the PRV assistant at /assistant-api/ on the portal's own origin, when ASSISTANT_UPSTREAM is set,
# e.g. ASSISTANT_UPSTREAM=http://prv-assistant:8703. Unset: no proxy, and the UI serves exactly as before.
#
# The assistant's address is looked up per request (resolver + variable), so this container starts and
# keeps serving the portal even when the assistant is down or not deployed: the chat then gets a 502 and
# the panel shows its "not reachable" message. The resolver is the container's own DNS server unless
# ASSISTANT_RESOLVER is set. nginx's resolver does not use DNS search domains: in Kubernetes give the
# full service name (http://prv-assistant.<namespace>.svc.cluster.local:8703).
set -eu

dir=/etc/nginx/assistant.d
conf="$dir/assistant.conf"
mkdir -p "$dir"
rm -f "$conf"
[ -n "${ASSISTANT_UPSTREAM:-}" ] || exit 0

resolver="${ASSISTANT_RESOLVER:-$(awk '/^nameserver/ { print $2; exit }' /etc/resolv.conf)}"
case "$resolver" in *:*) resolver="[$resolver]" ;; esac

cat > "$conf" <<EOF
location /assistant-api/ {
    resolver $resolver valid=30s ipv6=off;
    set \$assistant_upstream ${ASSISTANT_UPSTREAM%/};
    rewrite ^/assistant-api/(.*)\$ /api/\$1 break;
    proxy_pass \$assistant_upstream;
    proxy_http_version 1.1;
    proxy_set_header Connection "";
    proxy_set_header Host \$host;
    proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
    proxy_set_header Authorization \$http_authorization;
    # the reply streams line by line (status, cards, text): no buffering, and time for a live supplier
    # search (25-40 s when the portal cache has no fare)
    proxy_buffering off;
    proxy_read_timeout 90s;
    proxy_send_timeout 30s;
    client_max_body_size 16k;
    add_header Cache-Control "no-store" always;
}
EOF
echo "assistant proxy: /assistant-api/ -> ${ASSISTANT_UPSTREAM%/}/api/ (resolver $resolver)"

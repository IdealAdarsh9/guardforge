#!/bin/sh
# Starts Redis for GuardForge with a least-privilege ACL. Used by docker-compose.multi.yml and
# by the test suite (extra arguments are passed to redis-server).
#
#   REDIS_PASSWORD      required; the password of the `guardforge` user
#   REDIS_KEY_PREFIX    optional; must equal the application's REDIS_KEY_PREFIX (default guardforge)
#
# The built-in `default` user (which can run everything, including FLUSHALL/CONFIG) is disabled.
# The application user can touch only keys under its own prefix and only the commands the
# application actually issues (see app/shared_state.py).
set -eu
: "${REDIS_PASSWORD:?REDIS_PASSWORD must be set}"
prefix="${REDIS_KEY_PREFIX:-guardforge}"
case "$prefix" in *[!A-Za-z0-9_-]*|"") echo "invalid REDIS_KEY_PREFIX" >&2; exit 1;; esac
exec redis-server \
  --user default off \
  --user guardforge on ">${REDIS_PASSWORD}" "~${prefix}:*" -@all \
    +ping +time +get +set +del +exists +incr +decr +expire +pexpire +ttl +pttl \
    +hget +hset +hmget +hincrby +zadd +zrem +zcard +zcount +zremrangebyscore \
    +xadd +xrange +xrevrange +xtrim +xlen +evalsha +eval +script \
  "$@"

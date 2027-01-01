#!/bin/sh
# Work in an empty directory seeded by wrf_skin.py and the same WRF table files.
set -eu
export OMP_NUM_THREADS=1
ulimit -s unlimited
test "$(wc -l < exits.txt)" = 3
for stage in real wrf; do
    rc=0
    "$stage.exe" > "$stage.console" 2>&1 || rc=$?
    echo "$stage.exe $rc" >> exits.txt
    for channel in out error; do
        if [ -s "rsl.$channel.0000" ]; then
            cp "rsl.$channel.0000" "$stage.$channel.log"
        fi
    done
    if [ "$stage" = real ]; then
        marker='SUCCESS COMPLETE REAL_EM INIT'
    else
        marker='SUCCESS COMPLETE WRF'
    fi
    if [ "$rc" != 0 ] || ! grep -q "$marker" "$stage.console" "$stage".*.log 2>/dev/null; then
        tail -n 20 "$stage.console"
        if [ -s "$stage.error.log" ]; then tail -n 20 "$stage.error.log"; fi
        exit 1
    fi
    echo "Completed $stage"
done

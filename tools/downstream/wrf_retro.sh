#!/bin/sh
# Run only WRF, with REAL output and the two offline SST variants.
# Run from a fresh preparation folder. Provide physics tables in that folder.
set -eu
export OMP_NUM_THREADS=1
ulimit -s unlimited
case "${EDE_WRF_DAY:-20230331}" in
    20230331) month=03; day=31 ;;
    20230630) month=06; day=30 ;;
    20230930) month=09; day=30 ;;
    *) echo "Unregistered UTC cycle" >&2; exit 2 ;;
esac
stamp="2023-$month-$day"
for arm in fixed replacement; do
    (
        cd "$arm"
        for table in ../*.TBL ../RRTM* ../CAMtr* ../ETAMP*; do
            if [ -f "$table" ]; then ln -s "$table" .; fi
        done
        for file in namelist.input wrfinput_d01 wrfbdy_d01; do test -s "$file"; done
        test ! -e exits.txt
        echo "Starting $arm"
        rc=0
        wrf.exe > wrf.console 2>&1 || rc=$?
        echo "wrf.exe $rc" > exits.txt
        for channel in out error; do
            if [ -s "rsl.$channel.0000" ]; then
                cp "rsl.$channel.0000" "wrf.$channel.log"
            fi
        done
        if [ "$rc" != 0 ] || ! grep -q 'SUCCESS COMPLETE WRF' wrf.console wrf.*.log 2>/dev/null; then
            tail -n 20 wrf.console
            if [ -s wrf.error.log ]; then tail -n 20 wrf.error.log; fi
            exit 1
        fi
        test -s "wrfout_d01_${stamp}_00:00:00" || test -s "wrfout_d01_${stamp}_00_00_00"
        echo "Completed $arm"
    )
done

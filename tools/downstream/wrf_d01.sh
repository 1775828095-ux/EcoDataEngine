#!/bin/sh
# W23 development baseline on the Atlantic coast. One 3-hour forecast, UTC.
set -eu
export OMP_NUM_THREADS=1
ulimit -s unlimited
case "${EDE_WRF_DAY:-20230331}" in
    20230331) month=03; day=31 ;;
    20230630) month=06; day=30 ;;
    20230901) month=09; day=01 ;;
    20231201) month=12; day=01 ;;
    20230930) month=09; day=30 ;;
    20231231) month=12; day=31 ;;
    20230417) month=04; day=17 ;;
    20230517) month=05; day=17 ;;
    20231017) month=10; day=17 ;;
    20231117) month=11; day=17 ;;
    20230103|20230407|20230707|20231007|20230207|20230501|20230804|20231107|20230307|20230607|20230908|20231208|20230110|20230424|20230714|20231024|20230214|20230508|20230811|20231124|20230314|20230614|20230915|20231215|20230117|20230721|20231031|20230221|20230524|20230818|20230321|20230621|20230922|20231222|20230124|20230728|20230228|20230531|20230825|20230131)
        month=${EDE_WRF_DAY#2023}
        month=${month%??}
        day=${EDE_WRF_DAY#??????}
        ;;
    *) echo "Unregistered UTC cycle" >&2; exit 2 ;;
esac
stamp="2023-$month-$day"
cat > namelist.wps <<WPS
&share
 wrf_core = 'ARW',
 max_dom = 1,
 start_date = '${stamp}_00:00:00',
 end_date = '${stamp}_03:00:00',
 interval_seconds = 10800,
 io_form_geogrid = 2,
/
&geogrid
 parent_id = 1, parent_grid_ratio = 1,
 i_parent_start = 1, j_parent_start = 1,
 e_we = 61, e_sn = 61,
 geog_data_res = 'lowres',
 dx = 30000, dy = 30000,
 map_proj = 'lambert',
 ref_lat = 32.0, ref_lon = -79.0,
 truelat1 = 30.0, truelat2 = 60.0, stand_lon = -80.0,
 geog_data_path = './WPS_GEOG_LOW_RES',
/
&ungrib
 out_format = 'WPS', prefix = 'FILE',
/
&metgrid
 fg_name = 'FILE', io_form_metgrid = 2,
/
WPS
cat > namelist.input <<WRF
&time_control
 run_days = 0, run_hours = 3, run_minutes = 0, run_seconds = 0,
 start_year = 2023, start_month = $month, start_day = $day, start_hour = 00,
 end_year = 2023, end_month = $month, end_day = $day, end_hour = 03,
 interval_seconds = 10800,
 input_from_file = .true.,
 history_interval = 180, frames_per_outfile = 2,
 restart = .false.,
 io_form_history = 2, io_form_restart = 2,
 io_form_input = 2, io_form_boundary = 2,
/
&domains
 time_step = 120, max_dom = 1,
 e_we = 61, e_sn = 61, e_vert = 35,
 p_top_requested = 5000,
 num_metgrid_levels = 29, num_metgrid_soil_levels = 4,
 dx = 30000, dy = 30000,
 grid_id = 1, parent_id = 0,
 i_parent_start = 1, j_parent_start = 1,
 parent_grid_ratio = 1, parent_time_step_ratio = 1,
/
&physics
 mp_physics = 3, ra_lw_physics = 1, ra_sw_physics = 1,
 radt = 30, sf_sfclay_physics = 1, sf_surface_physics = 2,
 bl_pbl_physics = 1, bldt = 0, cu_physics = 1, cudt = 5,
 num_soil_layers = 4, num_land_cat = 21, sst_update = 0,
/
&fdda
/
&dynamics
 w_damping = 1, diff_opt = 1, km_opt = 4, non_hydrostatic = .true.,
/
&bdy_control
 spec_bdy_width = 5, spec_zone = 1, relax_zone = 4, specified = .true.,
/
&grib2
/
&namelist_quilt
 nio_tasks_per_group = 0, nio_groups = 1,
/
WRF

run_stage() {
    name=$1
    marker=$2
    echo "Starting $name.exe"
    rc=0
    "$name.exe" > "$name.console" 2>&1 || rc=$?
    echo "$name.exe $rc" >> exits.txt
    for channel in out error; do
        if [ -s "rsl.$channel.0000" ]; then
            cp "rsl.$channel.0000" "$name.$channel.log"
        fi
    done
    if [ "$rc" != 0 ] || ! grep -q "$marker" "$name.console" "$name"*.log* 2>/dev/null; then
        tail -n 18 "$name.console"
        for log in "$name"*.log*; do
            if [ -f "$log" ]; then tail -n 16 "$log"; fi
        done
        exit 1
    fi
    echo "Completed $name.exe"
}

run_stage geogrid 'Successful completion'
test -s geo_em.d01.nc
run_stage ungrib 'Successful completion'
if [ -s "FILE:${stamp}_00" ]; then prefix=FILE:; else prefix=FILE_; fi
test -s "${prefix}${stamp}_00"
test -s "${prefix}${stamp}_03"
# This pair has the same level/field inventory in the uncompressed WPS format.
test "$(wc -c < "${prefix}${stamp}_00")" = "$(wc -c < "${prefix}${stamp}_03")"
run_stage metgrid 'Successful completion'
for hour in 00 03; do
    stem=met_em.d01.${stamp}_${hour}
    test -s "$stem:00:00.nc" || test -s "${stem}_00_00.nc"
done
run_stage real 'SUCCESS COMPLETE REAL_EM INIT'
test -s wrfinput_d01
test -s wrfbdy_d01
run_stage wrf 'SUCCESS COMPLETE WRF'
test -s "wrfout_d01_${stamp}_00:00:00" || test -s "wrfout_d01_${stamp}_00_00_00"

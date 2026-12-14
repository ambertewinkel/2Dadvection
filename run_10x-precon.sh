#!/bin/bash

# Timing test of AdHImEx with five preconditioner setups (Claude 10-12-2026), based on run_20x-fourthversion.sh:
# same swift nondivergent flow test (153x153 lowerleftGP grid) and the same 20 nt/dt combinations, 10 loops.
#   precon_none:      solver gmresm, no preconditioner (as in the earlier timing runs)
#   precon_jacobi:    solver gmresm_precon, preconditioner jacobi
#   precon_upwindlu:  solver gmresm_precon, preconditioner upwind_lu
#   precon_upwindsgs: solver gmresm_precon, preconditioner upwind_sgs (sgs_iterations 1)
#   precon_upwindsgsnumpy: solver gmresm_precon, preconditioner upwind_sgs_numpy (sgs_iterations 1): the same SGS with NumPy instead of numba
# The configs are config/config_swiftnondiv_sine-timing-llnt<nt>dt<dt>-precon_<setup>.yml, made by make_configs_precon_timing.py.
# Within each loop the five setups run one after another for each nt/dt, so that slow changes in the load
# of the machine affect all five in the same way.
#
# Run from the repository folder, writing the output to a text file for get_values_timing.py --precon, e.g.
#     ./run_10x-precon.sh > output_adhimex_precon_10x.txt

echo "Started script"
sleep 1800
echo "Started"

# nt, dt as printed in the header, dt as in the config name
cases=("50 2.0 2_0" "80 1.25 1_25" "100 1.0 1_0" "125 0.8 0_8" "160 0.625 0_625" "200 0.5 0_5" "250 0.4 0_4"
       "320 0.3125 0_3125" "400 0.25 0_25" "500 0.2 0_2" "625 0.16 0_16" "800 0.125 0_125" "1000 0.1 0_1"
       "1250 0.08 0_08" "1600 0.0625 0_0625" "2000 0.05 0_05" "2500 0.04 0_04" "3200 0.03125 0_03125"
       "4000 0.025 0_025" "5000 0.02 0_02")
setups=(none jacobi upwindlu upwindsgs upwindsgsnumpy)

for i in {1..10}
do
    echo "Runs #$i"
    echo ""
    for case in "${cases[@]}"
    do
        read nt dt dtname <<< "$case"
        for setup in "${setups[@]}"
        do
            echo "-------------- nt $nt dt $dt ll precon_$setup --------------"
            py run_model.py config_swiftnondiv_sine-timing-llnt${nt}dt${dtname}-precon_$setup
            echo ""
        done
    done
    echo ""
    echo ""
done

echo "Done"

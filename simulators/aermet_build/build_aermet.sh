#!/usr/bin/env bash
# Downloads EPA's official AERMET Fortran source (the meteorological
# preprocessor AERMOD's own SURFFILE/PROFFILE inputs are built from) and
# compiles a native Linux binary with gfortran, same pattern as
# simulators/aermod_build/build_aermod.sh. Built 2026-08-29 to verify this
# project's own compiled AERMOD against Project Prairie Grass using a
# current-version AERMET, since the EPA-published Prairie Grass met files
# were built with an older, incompatible AERMET version (real, confirmed
# error: "MEOPEN: Met. Data Error; Incompatible Version of AERMET: 02222").
#
# Usage: ./build_aermet.sh
# Result: ./aermet  (a native Linux executable, gitignored, not committed)
set -euo pipefail
cd "$(dirname "$0")"

SOURCE_URL="https://gaftp.epa.gov/Air/aqmg/SCRAM/models/met/aermet/aermet_source.zip"
# Real, exact compile order from EPA's own gfortran-aermet_allwarn.bat,
# shipped inside aermet_source.zip.
SRC_FILES=(mod_file_units mod_main1 mod_upperair mod_surface mod_onsite
           mod_pbl mod_read_input mod_reports mod_misc aermet)

rm -rf src && mkdir src
curl -sL "$SOURCE_URL" -o aermet_source.zip
unzip -oq aermet_source.zip -d src

FLAGS="-O2 -std=f2008 -ffree-form -Wno-compare-reals -Wno-character-truncation -fallow-argument-mismatch"
for f in "${SRC_FILES[@]}"; do
    gfortran -c $FLAGS "src/$f.f90" -o "$f.o" -J.
done

gfortran -o aermet -O2 "${SRC_FILES[@]/%/.o}"
rm -f ./*.o ./*.mod
echo "Built ./aermet"

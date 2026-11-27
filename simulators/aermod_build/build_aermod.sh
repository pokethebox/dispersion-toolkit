#!/usr/bin/env bash
# Downloads EPA's official AERMOD Fortran source and compiles a native Linux
# binary with gfortran. See docs/reports/STAGE_6-2.md for why this is done
# from source rather than using the Windows executable the implementation
# guide originally pointed to.
#
# Usage: ./build_aermod.sh
# Result: ./aermod  (a native Linux executable, gitignored, not committed)
set -euo pipefail
cd "$(dirname "$0")"

SOURCE_URL="https://gaftp.epa.gov/Air/aqmg/SCRAM/models/preferred/aermod/aermod_source.zip"
SRC_FILES=(modules grsm aermod setup coset soset reset meset ouset inpsum
           metext iblval siggrid tempgrid windgrid calc1 calc2 prise arise
           prime sigmas pitarea uninam output evset evcalc evoutput rline bline)

rm -rf src && mkdir src
curl -sL "$SOURCE_URL" -o aermod_source.zip
unzip -oq aermod_source.zip -d src
SRC_DIR=$(find src -mindepth 1 -maxdepth 1 -type d | head -1)

FLAGS="-fbounds-check -O2 -std=legacy -w"
for f in "${SRC_FILES[@]}"; do
    gfortran -c $FLAGS "$SRC_DIR/$f.f" -o "$f.o"
done

gfortran -o aermod -O2 "${SRC_FILES[@]/%/.o}"
rm -f ./*.o
echo "Built ./aermod"

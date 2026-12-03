#!/bin/bash

#
# Unpacks data for examples
#

# where to unpack to: $MTUQ_DATA_PATH/examples, if set, or otherwise the
# directory in which this script resides
if [ -n "$MTUQ_DATA_PATH" ]; then
    mkdir -p "$MTUQ_DATA_PATH/examples"
    destination=$(cd "$MTUQ_DATA_PATH/examples" && pwd)
else
    destination=$(cd $(dirname ${BASH_SOURCE[0]}) && pwd)
fi

# navigate to mtuq/data
cd $(dirname ${BASH_SOURCE[0]})
wd=$PWD

for filename in \
    20090407201255351.tgz 20210809074550.tgz SPECFEM3D_SGT.tgz SPECFEM3D_SAC.tgz;
do
    cd $wd
    cd $(dirname $filename)
    echo "Unpacking $filename"
    tar -xzf $filename -C "$destination"
done
echo "Done"
echo ""


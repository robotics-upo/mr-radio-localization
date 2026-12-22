#!/bin/bash
# Download and unpack the authors' dataset (doi:10.7910/DVN/KNKWMJ) in <dir>.
set -euo pipefail
dir="${1:?usage: $0 <dir>}"
mkdir -p "$dir"
archive="$dir/mr_radio_dataset.tar.gz"
curl -fL -C - --retry 5 -o "$archive" https://dataverse.harvard.edu/api/access/datafile/13185888
echo "0f6512ecd2547814208b914ceebec6c6  $archive" | md5sum -c -
tar -xzf "$archive" -C "$dir"
rm "$archive"

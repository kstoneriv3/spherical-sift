#!/bin/sh
# Download SIFTS 1.1, the program of Cruz-Mota et al. (GPL 3 or later), and apply our changes.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$here/../data"
cd "$here/../data"
[ ! -e SIFTS_v1.1 ] || { echo "data/SIFTS_v1.1 exists already"; exit 0; }
curl -fsSL https://javiercruz.com/files/SIFTS_v1.1.tar.gz -o SIFTS_v1.1.tar.gz
echo "03fa0599047a9e6d3b0cd23b0196641a99293d28168f1d9f533d0350e1493242  SIFTS_v1.1.tar.gz" | sha256sum -c -
tar xzf SIFTS_v1.1.tar.gz
rm SIFTS_v1.1/Utils/computeRotatedDescriptor.m  # replaced by the faster one in sifts/
patch -d SIFTS_v1.1 -p1 <"$here/ours.patch"

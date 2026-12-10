#!/bin/sh
# Read the ELF headers and dynamic tags of explicitly supplied files.
set -eu

if [ "$#" -eq 0 ]; then
    printf 'Usage: sh elf-deps.sh ELF [ELF ...]\n' >&2
    exit 2
fi

for elf do
    printf '\n--- %s ---\n' "$elf"
    stat -L --printf='bytes=%s\n' -- "$elf"
    readelf -h -d -- "$elf"
done

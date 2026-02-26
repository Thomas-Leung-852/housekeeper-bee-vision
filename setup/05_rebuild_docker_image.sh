#!/bin/bash

cd ../src
c_dir=$(pwd)

echo "========================================"
echo " Create Docker image                    "
echo "========================================"

docker compose down

img_id_=$(docker image ls | grep housekeeper-bee-vision | awk '{print $3}')

echo "$img_id"

if [ ! -z "$img_id" ]; then
   docker image rm $img_id
fi

docker compose build --no-cache





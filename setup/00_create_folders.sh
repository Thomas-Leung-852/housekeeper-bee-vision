#!/bin/bash

cd ../src

c_dir=$(pwd)

mkdir -p "$c_dir/data"
mkdir -p "$c_dir/ssl"
mkdir -p "$c_dir/tmp"

sudo chown -R $USER:$USER "$c_dir/data"
sudo chown -R $USER:$USER "$c_dir/ssl"
sudo chown -R $USER:$USER "$c_dir/tmp"









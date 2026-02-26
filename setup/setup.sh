#!/bin/bash

setup_dir=$(pwd)

echo "==================================="
echo "Create docker volume mount folders "
echo "==================================="
cd $setup_dir
./00_create_folders.sh
wait

echo "============================="
echo "Build and create docker image"
echo "============================="
cd $setup_dir
./05_rebuild_docker_image.sh
wait

echo "==================================="
echo "Create Auto start file after reboot"
echo "==================================="
cd $setup_dir
./10_create_autostart.sh
wait

echo "============================="
echo " Set firewall                "
echo "============================="
cd $setup_dir
./15_firewall.sh
wait

echo "============================="
echo "Create run.sh file           "
echo "============================="
cd $setup_dir
./20_create_run.sh
wait

echo "Setup Completed! you need reboot to apply the changes."




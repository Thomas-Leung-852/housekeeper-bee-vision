#!/bin/bash

cd ../src
c_dir=$(pwd)
echo "Working directory: $c_dir"

# Check if run.sh exists and delete it
if [ -f "./run.sh" ]; then
    echo "Removing existing run.sh..."
    sudo rm ./run.sh
fi

# Create new run.sh
sudo touch run.sh

# Write content to run.sh
echo "cd $c_dir
docker compose up
" | sudo tee -a $c_dir/run.sh > /dev/null

# Make all .sh files executable
sudo chmod +x *.sh

# Change ownership to current user
sudo chown $USER:$USER run.sh

echo "✅ run.sh created successfully"

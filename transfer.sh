#!/usr/bin/env bash

if [ -z "$1" ]; then
    echo "Error: Please provide the path to the folder."
    echo "Usage: ./transfer.sh /path/to/folder"
    exit 1
fi

FOLDER_PATH="$1"

echo "Transferring '$FOLDER_PATH' to remote server..."

scp -P 4422 -r "$FOLDER_PATH" imd_npad_ssh:~/code/project # Edit your key name of something

if [ $? -eq 0 ]; then
    echo "Transfer completed successfully!"
else
    echo "Transfer failed. Please check your connection or paths."
    exit 1
fi

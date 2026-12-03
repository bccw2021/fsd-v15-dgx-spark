#!/bin/bash

USE_TMUX=1
if ! command -v tmux &> /dev/null; then
    USE_TMUX=0
    echo "tmux could not be found. Falling back to non-tmux mode (sequential execution)."
fi

DOWNLOADER=""
if command -v aria2c &> /dev/null; then
    DOWNLOADER="aria2c"
elif command -v wget &> /dev/null; then
    DOWNLOADER="wget"
elif command -v curl &> /dev/null; then
    DOWNLOADER="curl"
else
    echo "No downloader found. Please install one of: aria2c, wget, curl."
    exit 1
fi

TMP_DOWNLOAD_DIR="${TMP_DOWNLOAD_DIR:-/root/autodl-tmp/navsim_tmp_download}"
mkdir -p "$TMP_DOWNLOAD_DIR"

SESSION_NAME="download_session"
if [ "$USE_TMUX" -eq 1 ]; then
    tmux new-session -d -s "$SESSION_NAME" -n "main_window"
fi

# Function to download and extract files in a tmux pane
download_file_in_pane() {
    url=$1
    filename=$2
    if [ "$DOWNLOADER" = "aria2c" ]; then
        tmux send-keys -t "$SESSION_NAME" "echo Downloading $url as $filename...; aria2c -x 16 -s 64 -j 8 -d '$TMP_DOWNLOAD_DIR' -o '$filename' '$url'" C-m
    elif [ "$DOWNLOADER" = "wget" ]; then
        tmux send-keys -t "$SESSION_NAME" "echo Downloading $url as $filename...; wget -O '$TMP_DOWNLOAD_DIR/$filename' '$url'" C-m
    else
        tmux send-keys -t "$SESSION_NAME" "echo Downloading $url as $filename...; curl -L -o '$TMP_DOWNLOAD_DIR/$filename' '$url'" C-m
    fi
}

download_file() {
    url=$1
    filename=$2

    echo "Downloading $url as $filename..."
    if [ "$DOWNLOADER" = "aria2c" ]; then
        aria2c -x 16 -s 64 -j 8 -d "$TMP_DOWNLOAD_DIR" -o "$filename" "$url"
    elif [ "$DOWNLOADER" = "wget" ]; then
        wget -O "$TMP_DOWNLOAD_DIR/$filename" "$url"
    else
        curl -L -o "$TMP_DOWNLOAD_DIR/$filename" "$url"
    fi
}

# Function to extract and sync files in a tmux pane
extract_and_sync_in_pane() {
    tar_file=$1
    folder_name=$2
    tmux send-keys -t "$SESSION_NAME" "echo 'Extracting $tar_file...'; tar -xzf '$tar_file' -C '$TMP_DOWNLOAD_DIR'; rm '$tar_file'" C-m

    # Sync extracted files from the folder inside tmp_download to the target directory
    tmux send-keys -t "$SESSION_NAME" "echo Syncing files from $folder_name to trainval_sensor_blobs/trainval...; rsync -rv '$TMP_DOWNLOAD_DIR/$folder_name/' ./trainval_sensor_blobs/trainval" C-m

    # Remove the extracted folder after syncing
    tmux send-keys -t "$SESSION_NAME" "echo Cleaning up $folder_name...; rm -rf '$TMP_DOWNLOAD_DIR/$folder_name'" C-m
}

extract_and_sync() {
    tar_file=$1
    folder_name=$2

    echo "Extracting $tar_file..."
    tar -xzf "$tar_file" -C "$TMP_DOWNLOAD_DIR"
    rm "$tar_file"

    echo "Syncing files from $folder_name to trainval_sensor_blobs/trainval..."
    rsync -rv "$TMP_DOWNLOAD_DIR/${folder_name}/" ./trainval_sensor_blobs/trainval

    echo "Cleaning up $folder_name..."
    rm -rf "$TMP_DOWNLOAD_DIR/${folder_name}"
}

# Function to handle processing each split file in its own tmux pane
process_split_in_pane() {
    split=$1

    # Dynamically name the files for current and history
    file_name_current="navtrain_current_${split}.tgz"
    file_name_history="navtrain_history_${split}.tgz"

    # Download the first file (current split) in the current pane
    download_file_in_pane "https://s3.eu-central-1.amazonaws.com/avg-projects-2/navsim/navtrain_current_${split}.tgz" "$file_name_current"
    
    # Extract and sync files in the current pane (after the download is complete)
    extract_and_sync_in_pane "$TMP_DOWNLOAD_DIR/$file_name_current" "current_split_${split}"
    
    # Once the first download starts, split the window to handle the second download
    tmux split-window -h -t "$SESSION_NAME"

    # Download and extract the second file (history split) in the new pane
    download_file_in_pane "https://s3.eu-central-1.amazonaws.com/avg-projects-2/navsim/navtrain_history_${split}.tgz" "$file_name_history"
    
    # Extract and sync files in the new pane (after the second download is complete)
    extract_and_sync_in_pane "$TMP_DOWNLOAD_DIR/$file_name_history" "history_split_${split}"
}

process_split() {
    split=$1

    file_name_current="navtrain_current_${split}.tgz"
    file_name_history="navtrain_history_${split}.tgz"

    download_file "https://s3.eu-central-1.amazonaws.com/avg-projects-2/navsim/navtrain_current_${split}.tgz" "$file_name_current"
    extract_and_sync "$TMP_DOWNLOAD_DIR/$file_name_current" "current_split_${split}"

    download_file "https://s3.eu-central-1.amazonaws.com/avg-projects-2/navsim/navtrain_history_${split}.tgz" "$file_name_history"
    extract_and_sync "$TMP_DOWNLOAD_DIR/$file_name_history" "history_split_${split}"
}

# Download and extract the OpenScene dataset in its own tmux pane
if [ "$USE_TMUX" -eq 1 ]; then
    tmux new-window -t "$SESSION_NAME" -n "openscene"
    download_file_in_pane "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_metadata_trainval.tgz" "openscene_metadata_trainval.tgz"
    tmux send-keys -t "$SESSION_NAME" "echo 'Extracting OpenScene metadata...'; tar -xzf '$TMP_DOWNLOAD_DIR/openscene_metadata_trainval.tgz' -C '$TMP_DOWNLOAD_DIR'; rm '$TMP_DOWNLOAD_DIR/openscene_metadata_trainval.tgz'; mv '$TMP_DOWNLOAD_DIR/openscene-v1.1/meta_datas' trainval_navsim_logs; rm -rf '$TMP_DOWNLOAD_DIR/openscene-v1.1'" C-m
else
    download_file "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_metadata_trainval.tgz" "openscene_metadata_trainval.tgz"
    echo "Extracting OpenScene metadata..."
    tar -xzf "$TMP_DOWNLOAD_DIR/openscene_metadata_trainval.tgz" -C "$TMP_DOWNLOAD_DIR"
    rm "$TMP_DOWNLOAD_DIR/openscene_metadata_trainval.tgz"
    mv "$TMP_DOWNLOAD_DIR/openscene-v1.1/meta_datas" trainval_navsim_logs
    rm -rf "$TMP_DOWNLOAD_DIR/openscene-v1.1"
fi

# Create target directory for extracted files
mkdir -p trainval_sensor_blobs/trainval

# Create tmux panes for downloading and processing splits
for split in {1..4}; do
    if [ "$USE_TMUX" -eq 1 ]; then
        tmux new-window -t "$SESSION_NAME" -n "split_${split}"  # Create a new window for each split
        process_split_in_pane "$split"
    else
        process_split "$split"
    fi
done

if [ "$USE_TMUX" -eq 1 ]; then
    tmux attach-session -t "$SESSION_NAME"  # Attach to the tmux session
fi
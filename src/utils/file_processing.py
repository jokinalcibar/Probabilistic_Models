#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 2/16/24 at 11:59:37

@author: jalcibar
"""

import os
import shutil


def delete_all_files(directory):
    """
    Delete all files inside a directory or subdirectories (does not delete directories)

    Args:
    - directory (str): The path to the directory whose contents are to be deleted.
    """
    # Loop through items in the provided directory
    for item in os.listdir(directory):
        item_path = os.path.join(directory, item)
        if os.path.isfile(item_path):
            os.remove(item_path)
        elif os.path.isdir(item_path):
            # If the item is a directory, repeat the process for the directory
            delete_all_files(item_path)


def delete_contents_of_directory(dir_path):
    """
    Deletes all files and directories in the specified directory.

    Args:
    - dir_path (str): The path to the directory whose contents are to be deleted.
    """
    # Check if the specified path exists and is a directory
    if not os.path.isdir(dir_path):
        print("The specified path does not exist or is not a directory.")
        return
    try:
        for item_name in os.listdir(dir_path):
            item_path = os.path.join(dir_path, item_name)
            if os.path.isfile(item_path) or os.path.islink(item_path):
                os.remove(item_path)  # Remove files and links
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)  # Remove directories
    except Exception as e:
        print(f"An error occurred: {e}")

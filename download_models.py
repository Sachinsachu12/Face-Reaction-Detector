import os
import sys
import urllib.request

ONNX_MODEL_URL = "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
CASCADE_URL = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"

ONNX_FILENAME = "emotion-ferplus-8.onnx"
CASCADE_FILENAME = "haarcascade_frontalface_default.xml"

def download_progress(block_num, block_size, total_size):
    read_so_far = block_num * block_size
    if total_size > 0:
        percent = min(100, read_so_far * 100 // total_size)
        mb_so_far = read_so_far / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        sys.stdout.write(f"\rProgress: {percent}% ({mb_so_far:.2f} MB of {mb_total:.2f} MB)")
        sys.stdout.flush()
    else:
        kb_so_far = read_so_far / 1024
        sys.stdout.write(f"\rProgress: {kb_so_far:.2f} KB downloaded")
        sys.stdout.flush()

def download_file(url, destination):
    print(f"\nDownloading: {url} -> {destination}")
    try:
        urllib.request.urlretrieve(url, destination, download_progress)
        print("\nDownload complete!")
    except Exception as e:
        print(f"\nError downloading {url}: {e}")
        sys.exit(1)

def main():
    print("=== Model Downloader ===")
    
    # Download ONNX model
    if not os.path.exists(ONNX_FILENAME):
        download_file(ONNX_MODEL_URL, ONNX_FILENAME)
    else:
        print(f"'{ONNX_FILENAME}' already exists. Skipping download.")
        
    # Download Cascade classifier
    if not os.path.exists(CASCADE_FILENAME):
        download_file(CASCADE_URL, CASCADE_FILENAME)
    else:
        print(f"'{CASCADE_FILENAME}' already exists. Skipping download.")
        
    print("\nAll models ready!")

if __name__ == "__main__":
    main()

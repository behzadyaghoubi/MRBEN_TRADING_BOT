#!/usr/bin/env python3
"""
Safe Live Restart Tool
Creates configuration snapshots and manages safe restarts
"""

import hashlib
import json
import os
import shutil
from datetime import datetime
from pathlib import Path


def create_snapshot():
    """Create configuration snapshot"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    snapshot_dir = f"/workspace/backups/configs/LIVE_{timestamp}"
    
    # Create snapshot directory
    os.makedirs(snapshot_dir, exist_ok=True)
    
    # Files to backup
    config_files = [
        "/workspace/configs/live_multi.yaml",
        "/workspace/configs/live_multi_crypto.yaml",
        "/workspace/config/settings.json",
        "/workspace/mrben/deployment_config.yaml"
    ]
    
    manifest = {
        "timestamp": timestamp,
        "files": {},
        "hashes": {}
    }
    
    print(f"Creating snapshot in: {snapshot_dir}")
    
    for config_file in config_files:
        if os.path.exists(config_file):
            # Copy file
            filename = os.path.basename(config_file)
            dest_path = os.path.join(snapshot_dir, filename)
            shutil.copy2(config_file, dest_path)
            
            # Calculate hash
            with open(config_file, 'rb') as f:
                file_hash = hashlib.sha256(f.read()).hexdigest()
            
            manifest["files"][filename] = {
                "original_path": config_file,
                "backup_path": dest_path,
                "size": os.path.getsize(config_file)
            }
            manifest["hashes"][filename] = file_hash
            
            print(f"  ✅ Backed up: {config_file}")
        else:
            print(f"  ⚠️ Not found: {config_file}")
    
    # Save manifest
    manifest_path = os.path.join(snapshot_dir, "manifest.json")
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    
    # Generate immutable manifest report
    report_path = f"/workspace/reports/ops/SNAPSHOT_{timestamp}.md"
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    
    with open(report_path, 'w') as f:
        f.write(f"# Configuration Snapshot Report\n\n")
        f.write(f"**Timestamp:** {timestamp}\n")
        f.write(f"**Snapshot Directory:** {snapshot_dir}\n\n")
        
        f.write("## Backed Up Files\n\n")
        for filename, info in manifest["files"].items():
            f.write(f"- **{filename}**\n")
            f.write(f"  - Original: `{info['original_path']}`\n")
            f.write(f"  - Backup: `{info['backup_path']}`\n")
            f.write(f"  - Size: {info['size']} bytes\n")
            f.write(f"  - SHA256: `{manifest['hashes'][filename]}`\n\n")
    
    print(f"Snapshot complete: {snapshot_dir}")
    print(f"Manifest report: {report_path}")
    
    return snapshot_dir


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Safe Live Restart Tool')
    parser.add_argument('--snapshot-only', action='store_true', help='Create snapshot only')
    
    args = parser.parse_args()
    
    if args.snapshot_only:
        create_snapshot()
    else:
        print("Use --snapshot-only to create configuration snapshot")


if __name__ == "__main__":
    main()
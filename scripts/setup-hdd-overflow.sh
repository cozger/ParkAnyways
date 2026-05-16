#!/bin/bash
# Mount the already-formatted overflow HDD and prepare it as the parking
# recorder's overflow target.
#
# The user formatted /dev/sda1 as FAT32 (label "HDD", UUID 852B-7012) before
# this script existed, so this is a mount-only flow — no destructive ops.
#
# *** Heads-up: FAT32 has a 4 GiB per-file limit. ***
# Today's 15-min H.264 segments average ~1.7 GiB (max ~2.1 GiB observed),
# so we have ~2x headroom. A high-motion night segment could in theory
# exceed 4 GiB; ffmpeg would then fail mid-write on that segment. If you
# want a permanent fix, reformat the partition as ext4 — see the
# REFORMAT_AS_EXT4 section at the bottom of this script (commented out).

set -euo pipefail

PART="/dev/sda1"
MOUNT_POINT="/mnt/hdd"
OWNER_USER="can"
OWNER_GROUP="can"
APP_SUBDIR="parking/recordings"
EXPECTED_UUID="852B-7012"
EXPECTED_LABEL="HDD"
EXPECTED_FSTYPE="vfat"

RED=$'\033[31m'
YEL=$'\033[33m'
GRN=$'\033[32m'
RST=$'\033[0m'

red() { printf '%s%s%s\n' "$RED" "$*" "$RST" >&2; }
yel() { printf '%s%s%s\n' "$YEL" "$*" "$RST"; }
grn() { printf '%s%s%s\n' "$GRN" "$*" "$RST"; }

if [ "$EUID" -ne 0 ]; then
    red "Must run as root (use sudo)."
    exit 1
fi

# --- Identity check ------------------------------------------------------

if [ ! -b "$PART" ]; then
    red "ERROR: $PART not found."
    exit 1
fi

CUR_UUID=$(blkid -s UUID -o value "$PART" 2>/dev/null || echo "")
CUR_LABEL=$(blkid -s LABEL -o value "$PART" 2>/dev/null || echo "")
CUR_FSTYPE=$(blkid -s TYPE -o value "$PART" 2>/dev/null || echo "")

echo "Found partition:  $PART"
echo "  UUID:    $CUR_UUID  (expected $EXPECTED_UUID)"
echo "  LABEL:   $CUR_LABEL  (expected $EXPECTED_LABEL)"
echo "  FSTYPE:  $CUR_FSTYPE  (expected $EXPECTED_FSTYPE)"
echo

if [ "$CUR_UUID" != "$EXPECTED_UUID" ] || [ "$CUR_FSTYPE" != "$EXPECTED_FSTYPE" ]; then
    red "Partition identity does not match what this script expects."
    red "Either you reformatted, or the disk topology changed."
    red "Re-check, then either edit the EXPECTED_* constants at the top of"
    red "this script or rerun after restoring the original layout."
    exit 1
fi

# --- Mount ---------------------------------------------------------------

mkdir -p "$MOUNT_POINT"

if findmnt "$MOUNT_POINT" >/dev/null 2>&1; then
    yel "$MOUNT_POINT is already mounted:"
    findmnt "$MOUNT_POINT"
else
    yel "Mounting $PART at $MOUNT_POINT..."
    # FAT32 has no POSIX permissions; uid/gid/umask map every file to `can`.
    mount -t vfat \
          -o "uid=$(id -u "$OWNER_USER"),gid=$(id -g "$OWNER_GROUP"),umask=0022" \
          "$PART" "$MOUNT_POINT"
fi

mkdir -p "$MOUNT_POINT/$APP_SUBDIR"
# chown is a no-op on vfat but harmless; if you later reformat to ext4 it
# becomes the real owner assignment.
chown "$OWNER_USER:$OWNER_GROUP" "$MOUNT_POINT" 2>/dev/null || true
chown -R "$OWNER_USER:$OWNER_GROUP" "$MOUNT_POINT/parking" 2>/dev/null || true

# --- fstab entry ---------------------------------------------------------

FSTAB_LINE="UUID=${EXPECTED_UUID}  ${MOUNT_POINT}  vfat  uid=$(id -u "$OWNER_USER"),gid=$(id -g "$OWNER_GROUP"),umask=0022,nofail,x-systemd.device-timeout=10  0  0"

if grep -q "UUID=${EXPECTED_UUID}" /etc/fstab; then
    yel "fstab already references this UUID; not appending duplicate."
else
    yel "Appending fstab entry (active, not commented — already verified above)."
    cp /etc/fstab "/etc/fstab.bak.$(date +%s)"
    {
        echo ""
        echo "# parking overflow HDD (added $(date -Iseconds))"
        echo "$FSTAB_LINE"
    } >> /etc/fstab
    systemctl daemon-reload
fi

# --- Final verification --------------------------------------------------

echo
grn "Mount + writability check:"
findmnt "$MOUNT_POINT" || true
df -h "$MOUNT_POINT" || true
sudo -u "$OWNER_USER" touch "$MOUNT_POINT/$APP_SUBDIR/.write-test"
sudo -u "$OWNER_USER" rm    "$MOUNT_POINT/$APP_SUBDIR/.write-test"
grn "Write test as $OWNER_USER: OK"

echo
yel "Next steps:"
echo "  1. Install the updated recorder unit (it already references"
echo "     /mnt/hdd via PARKING_OVERFLOW_DIR):"
echo "       sudo cp scripts/parking-recorder.service /etc/systemd/system/"
echo "       sudo systemctl daemon-reload"
echo "       sudo systemctl restart parking-recorder"
echo "  2. Watch the recorder log for the new 'recording_target' heartbeat field:"
echo "       journalctl -u parking-recorder.service -n 50 -f"
echo "  3. To dry-test the failover, temporarily set:"
echo "       sudo systemctl edit parking-recorder"
echo "     and add an override with PARKING_OVERFLOW_MIN_FREE_GB=300 to force"
echo "     immediate failover — then restart and watch logs."
echo
red "REMINDER: FAT32 4 GiB file-size limit."
red "  Today's worst-case segment is ~2.1 GiB. Plenty of headroom for now,"
red "  but a high-bitrate night segment could one day exceed 4 GiB and"
red "  break ffmpeg mid-write. Reformat to ext4 when convenient:"
red "    sudo umount /mnt/hdd"
red "    sudo mkfs.ext4 -F -L HDD1 /dev/sda1"
red "    # then edit /etc/fstab: change 'vfat ...' to 'ext4 defaults,nofail,...'"
red "    # and the EXPECTED_FSTYPE/UUID/LABEL at the top of this script."

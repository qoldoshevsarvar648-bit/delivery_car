#!/bin/bash
# =====================================================================
#  Kinect Robot - Raspberry Pi 3 / Pi 5 o'rnatish skripti
#  Raspberry Pi OS Lite (64-bit tavsiya etiladi; Trixie'da sinalgan). Ishga tushirish:
#      cd ~/KinectRobotPi && bash setup_pi.sh
#  64-bit OS'da OpenCV NEON bilan yig'ilgan - YOLO bir necha baravar tez ishlaydi.
# =====================================================================
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
USER_NAME="$(whoami)"
MODEL="$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || echo "noma'lum")"
echo "Model: $MODEL"
echo "Arxitektura: $(dpkg --print-architecture)  (arm64 = 64-bit)"

echo "== 1/5 Paketlar o'rnatilmoqda (numpy, Pillow, OpenCV, GPIO, serial) =="
sudo apt-get update
sudo apt-get install -y python3-numpy python3-pil python3-serial python3-opencv espeak-ng alsa-utils
# Yangi yadrolarda RPi.GPIO ishlamaydi; rpi-lgpio xuddi shu API'ni beradi
sudo apt-get install -y python3-rpi-lgpio 2>/dev/null || sudo apt-get install -y python3-rpi.gpio

echo "== 2/5 Linux'ning o'z Kinect kamera drayverini o'chirish =="
# gspca_kinect moduli Kinect kamerasini egallab oladi va libfreenect ishlamay qoladi
echo "blacklist gspca_kinect" | sudo tee /etc/modprobe.d/blacklist-kinect.conf >/dev/null
sudo modprobe -r gspca_kinect 2>/dev/null || true

echo "== 3/5 USB ruxsatlari (root'siz ishlashi uchun) =="
sudo tee /etc/udev/rules.d/66-kinect.rules >/dev/null <<'EOF'
# Xbox 360 Kinect: motor, kamera, audio
SUBSYSTEM=="usb", ATTR{idVendor}=="045e", ATTR{idProduct}=="02b0", MODE="0666", GROUP="plugdev"
SUBSYSTEM=="usb", ATTR{idVendor}=="045e", ATTR{idProduct}=="02ad", MODE="0666", GROUP="plugdev"
SUBSYSTEM=="usb", ATTR{idVendor}=="045e", ATTR{idProduct}=="02ae", MODE="0666", GROUP="plugdev"
SUBSYSTEM=="usb", ATTR{idVendor}=="045e", ATTR{idProduct}=="02c2", MODE="0666", GROUP="plugdev"
SUBSYSTEM=="usb", ATTR{idVendor}=="045e", ATTR{idProduct}=="02be", MODE="0666", GROUP="plugdev"
SUBSYSTEM=="usb", ATTR{idVendor}=="045e", ATTR{idProduct}=="02bf", MODE="0666", GROUP="plugdev"
EOF
sudo udevadm control --reload-rules && sudo udevadm trigger
sudo usermod -aG plugdev,gpio,dialout "$USER_NAME"

CFG=/boot/config.txt; [ -f /boot/firmware/config.txt ] && CFG=/boot/firmware/config.txt
case "$MODEL" in
  *"Pi 5"*)
    # Pi 5: USB alohida RP1 kontrollerida (xHCI) - Pi 3 sozlamalari kerak emas
    echo "== 4/5 Pi 5: USB sozlamasi shart emas (RP1 xHCI) =="
    ;;
  *)
    echo "== 4/5 Pi 3 uchun USB sozlamasi =="
    # Pi 3 da USB 2.0 shinasi Ethernet bilan umumiy. USB tokini oshirish
    grep -q "^max_usb_current=1" "$CFG" || echo "max_usb_current=1" | sudo tee -a "$CFG" >/dev/null
    echo "== 4b USB drayveri: dwc2 (eski dwc_otg yangi yadroda Kinect kamerasi bilan ishlamaydi) =="
    grep -q "^dtoverlay=dwc2,dr_mode=host" "$CFG" || printf '[all]\ndtoverlay=dwc2,dr_mode=host\n' | sudo tee -a "$CFG" >/dev/null
    ;;
esac

echo "== 4c Tuzatilgan libfreenect'ni yig'ish (kamera javobini kutish/qayta so'rash patchi) =="
sudo apt-get install -y git cmake build-essential pkg-config libusb-1.0-0-dev
if [ ! -f "$DIR/libfreenect/lib/libfreenect.so.0" ]; then
    rm -rf "$DIR/libfreenect-src"
    git clone -q https://github.com/OpenKinect/libfreenect.git "$DIR/libfreenect-src"
    (cd "$DIR/libfreenect-src" && git checkout -q 09a1f09 && git apply "$DIR/libfreenect-pi.patch" \
      && mkdir -p build && cd build \
      && cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$DIR/libfreenect" \
           -DBUILD_EXAMPLES=OFF -DBUILD_FAKENECT=OFF -DBUILD_C_SYNC=OFF -DBUILD_CPP=OFF \
           -DBUILD_PYTHON3=OFF -DBUILD_OPENNI2_DRIVER=OFF >/dev/null \
      && make -j"$(nproc)" >/dev/null && make install >/dev/null)
fi
[ -f "$DIR/libfreenect/lib/libfreenect.so.0" ] && echo "libfreenect tayyor: $DIR/libfreenect"

if [ ! -f "$HOME/.libfreenect/audios.bin" ]; then
    echo "Eslatma: mikrofonlar uchun ~/.libfreenect/audios.bin yo'q (README: 'Barcha sensorlar, mikrofonlar va ovoz')"
fi

echo "== 5/5 Avtomatik ishga tushirish (systemd xizmati) =="
sed "s#__DIR__#$DIR#g; s#__USER__#$USER_NAME#g" "$DIR/kinect-robot.service" | \
    sudo tee /etc/systemd/system/kinect-robot.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable kinect-robot
echo
echo "Tayyor! Endi Pi'ni qayta yuklang:  sudo reboot"
echo "Qayta yuklangandan keyin robot o'zi ishga tushadi (to'xtatilgan rejimda)."
echo "Kinect tekshiruvi:  python3 $DIR/kinect_robot/kinect_check.py 6 --tilt"
echo "Loglar:             journalctl -u kinect-robot -f"
echo "Veb-panel:  http://$(hostname -I | awk '{print $1}'):8080"

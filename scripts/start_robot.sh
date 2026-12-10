
#!/usr/bin/env bash

set -eo pipefail

# ============================================================
# MEDROBOTS - SENSOR FUSION BRINGUP
# Jetson AGX Orin | ROS 2 Jazzy
# ============================================================

WS="$HOME/sensor_fusion_ws"
LOG_DIR="$WS/logs/$(date +%Y%m%d_%H%M%S)"
OUSTER_CONFIG="$HOME/sensor_recorder/logs/ouster.fusion.params.yaml"

mkdir -p "$LOG_DIR"

source /opt/ros/jazzy/setup.bash
source "$WS/install/setup.bash"

export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET

GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

PIDS=()
NAMES=()
CLEANED=0

info() {
    echo -e "${BLUE}[INFO]${NC} $*"
}

ok() {
    echo -e "${GREEN}[OK]${NC} $*"
}

warn() {
    echo -e "${YELLOW}[WARNING]${NC} $*"
}

error() {
    echo -e "${RED}[ERROR]${NC} $*"
}

# ------------------------------------------------------------
# Shutdown dos processos iniciados pelo script
# ------------------------------------------------------------

cleanup() {
    if [[ "$CLEANED" == "1" ]]; then
        return
    fi

    CLEANED=1

    echo ""
    info "A terminar os processos..."

    for pid in "${PIDS[@]}"; do
        kill -INT -- "-$pid" 2>/dev/null || true
    done

    sleep 3

    for pid in "${PIDS[@]}"; do
        kill -TERM -- "-$pid" 2>/dev/null || true
    done

    wait 2>/dev/null || true

    ok "Processos terminados."
    info "Logs disponíveis em: $LOG_DIR"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# ------------------------------------------------------------
# Iniciar processos com logs independentes
# ------------------------------------------------------------

start_process() {
    local name="$1"
    shift

    info "A iniciar $name..."

    setsid "$@" > "$LOG_DIR/$name.log" 2>&1 &

    local pid=$!

    PIDS+=("$pid")
    NAMES+=("$name")

    sleep 1

    if kill -0 "$pid" 2>/dev/null; then
        ok "$name iniciado - PID $pid"
    else
        error "$name não conseguiu arrancar."
        tail -n 15 "$LOG_DIR/$name.log"
        exit 1
    fi
}

# ------------------------------------------------------------
# Esperar pelo aparecimento de um node
# ------------------------------------------------------------

wait_node() {
    local node="$1"
    local limit="${2:-30}"

    for ((i=0; i<limit; i++)); do
        if timeout 4s ros2 node list 2>/dev/null |
            grep -Fxq "$node"; then

            ok "Node disponível: $node"
            return 0
        fi

        sleep 1
    done

    warn "Node não encontrado: $node"
    return 1
}

# ------------------------------------------------------------
# Configuração PointCloud das RealSense
# ------------------------------------------------------------

configure_camera_cloud() {

    local camera="$1"
    local node="/${camera}/${camera}"
    local params
    local param=""

    params=$(timeout 8s ros2 param list "$node" 2>/dev/null || true)

    if echo "$params" | grep -Eq '^[[:space:]]*pointcloud\.enable$'; then

        param="pointcloud.enable"

    elif echo "$params" | grep -Eq '^[[:space:]]*pointcloud__neon_\.enable$'; then

        param="pointcloud__neon_.enable"

    fi

    if [[ -n "$param" ]]; then

        info "$camera: filtro encontrado: $param"

        timeout 8s ros2 param set "$node" "$param" true || true

        sleep 2

        if timeout 5s ros2 topic list -t 2>/dev/null |
            grep -F "/${camera}/" |
            grep -Fq "sensor_msgs/msg/PointCloud2"; then

            ok "$camera: PointCloud nativa disponível."
            return 0
        fi

    fi

    warn "$camera: utilizar depth_image_proc."

    start_process "${camera}_cloud" \
        ros2 run depth_image_proc point_cloud_xyz_node \
        --ros-args \
        -r "__node:=${camera}_cloud_generator" \
        -r "image_rect:=/${camera}/${camera}/depth/image_rect_raw" \
        -r "camera_info:=/${camera}/${camera}/depth/camera_info" \
        -r "points:=/fusion/${camera}_points"
}

# ------------------------------------------------------------
# Verificar processos existentes
# ------------------------------------------------------------

echo ""
echo "=============================================="
echo " MEDROBOTS - SENSOR FUSION SYSTEM"
echo "=============================================="
echo ""

info "Logs: $LOG_DIR"

if [[ ! -f "$OUSTER_CONFIG" ]]; then
    error "Configuração Ouster não encontrada."
    exit 1
fi

EXISTING_NODES=$(timeout 8s ros2 node list 2>/dev/null || true)

for node in \
    /ouster/os_driver \
    /camera_1/camera_1 \
    /camera_2/camera_2 \
    /reeman_bridge; do

    if echo "$EXISTING_NODES" | grep -Fxq "$node"; then

        error "Já existe um node ativo: $node"
        error "Termina os drivers antigos antes de executar."
        exit 1

    fi
done

# ------------------------------------------------------------
# Buffer UDP
# ------------------------------------------------------------

BUFFER=$(sysctl -n net.core.rmem_max)

if [[ "$BUFFER" -lt 8388608 ]]; then

    warn "Buffer UDP abaixo do recomendado."

    sudo sysctl -w net.core.rmem_max=8388608

fi

ok "Buffer UDP: $(sysctl -n net.core.rmem_max)"

# ------------------------------------------------------------
# Ouster
# ------------------------------------------------------------

start_process ouster \
    ros2 launch ouster_ros driver.launch.py \
    "params_file:=$OUSTER_CONFIG" \
    viz:=false

wait_node /ouster/os_driver 30 || true

# ------------------------------------------------------------
# RealSense Camera 1
# ------------------------------------------------------------

start_process camera_1 \
    ros2 launch realsense2_camera rs_launch.py \
    camera_namespace:=/camera_1 \
    camera_name:=camera_1 \
    usb_port_id:=2-3.1 \
    enable_color:=true \
    enable_depth:=true \
    enable_infra1:=false \
    enable_infra2:=false \
    rgb_camera.color_profile:=640x480x15 \
    depth_module.depth_profile:=640x480x15

wait_node /camera_1/camera_1 30

# ------------------------------------------------------------
# RealSense Camera 2
# ------------------------------------------------------------

start_process camera_2 \
    ros2 launch realsense2_camera rs_launch.py \
    camera_namespace:=/camera_2 \
    camera_name:=camera_2 \
    usb_port_id:=2-3.2 \
    enable_color:=true \
    enable_depth:=true \
    enable_infra1:=false \
    enable_infra2:=false \
    rgb_camera.color_profile:=640x480x15 \
    depth_module.depth_profile:=640x480x15

wait_node /camera_2/camera_2 30

# ------------------------------------------------------------
# REEMAN Bridge
# ------------------------------------------------------------

start_process reeman \
    ros2 run reeman_ros2_bridge reeman_bridge

wait_node /reeman_bridge 30

# ------------------------------------------------------------
# Configurar PointCloud das duas RealSense
# ------------------------------------------------------------


start_process reeman_map \
    ros2 run reeman_ros2_bridge reeman_map_bridge

wait_node /reeman_map_bridge 30

# BEGIN SENSOR STATIC TF
start_process tf_ouster ros2 run tf2_ros static_transform_publisher --x 0.0 --y 0.0 --z 1.39 --roll -0.0049552704 --pitch -0.0138532238 --yaw 0.0000373188 --frame-id reeman_base_link --child-frame-id os_sensor --ros-args -r __node:=static_tf_ouster
start_process tf_camera_1 ros2 run tf2_ros static_transform_publisher --x 0.105 --y 0.0 --z 1.22 --roll 0.0 --pitch 0.0 --yaw 0.0 --frame-id reeman_base_link --child-frame-id camera_1_link --ros-args -r __node:=static_tf_camera_1
start_process tf_camera_2 ros2 run tf2_ros static_transform_publisher --x -0.105 --y 0.0 --z 1.22 --roll 0.0 --pitch 0.0 --yaw 3.141592653589793 --frame-id reeman_base_link --child-frame-id camera_2_link --ros-args -r __node:=static_tf_camera_2
# END SENSOR STATIC TF

configure_camera_cloud camera_1
configure_camera_cloud camera_2


# BEGIN FUSION ENGINE V2.1

start_process fusion \
    ros2 run pointcloud_fusion_cpp fusion_node \
    --ros-args \
    -p target_frame:=reeman_base_link \
    -p voxel_size:=0.03 \
    -p max_sync_seconds:=0.08 \
    -p camera_max_range:=5.0 \
    -p lidar_max_range:=30.0 \
    -p voxel_workers:="${FUSION_WORKERS:-4}"

# END FUSION ENGINE V2.1


sleep 3

# ------------------------------------------------------------
# Relatório inicial
# ------------------------------------------------------------

echo ""
info "Nodes ROS 2:"
ros2 node list

echo ""
info "PointClouds disponíveis:"
ros2 topic list -t | grep PointCloud2 || true

echo ""
info "Tópicos REEMAN:"
ros2 topic list | grep reeman || true

echo ""
info "Erros UDP acumulados:"
nstat -az | grep -E 'UdpInErrors|UdpRcvbufErrors' || true

# ------------------------------------------------------------
# Monitorização automática
# ------------------------------------------------------------

while true; do

    clear

    echo "=============================================="
    echo " MEDROBOTS - SENSOR FUSION MONITOR"
    echo "=============================================="
    echo " Data: $(date)"
    echo ""

    for i in "${!PIDS[@]}"; do

        if kill -0 "${PIDS[$i]}" 2>/dev/null; then
            ok "${NAMES[$i]} - PID ${PIDS[$i]}"
        else
            error "${NAMES[$i]} - TERMINADO"
            tail -n 5 "$LOG_DIR/${NAMES[$i]}.log"
        fi

    done

    echo ""
    echo "--------------- ROS 2 NODES ----------------"

    timeout 5s ros2 node list 2>/dev/null || true

    echo ""
    echo "--------------- POINTCLOUDS ----------------"

    timeout 5s ros2 topic list -t 2>/dev/null |
        grep PointCloud2 || true

    echo ""
    echo "--------------- UDP STATUS -----------------"

    nstat -az |
        grep -E 'UdpInErrors|UdpRcvbufErrors' || true

    echo ""
    echo "--------------- MEMORY ---------------------"

    free -h

    echo ""
    echo "Logs: $LOG_DIR"
    echo "Atualização automática: 10 segundos"
    echo "CTRL+C para terminar todos os processos."

    sleep 10

done

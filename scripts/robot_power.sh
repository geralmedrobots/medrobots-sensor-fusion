#!/usr/bin/env bash

set -eo pipefail

BACKUP="$HOME/sensor_fusion_ws/scripts/clocks_original.conf"

case "${1:-status}" in

    performance)

        if ! sudo nvpmodel -q | grep -q MODE_30W; then
            echo "ERROR: Expected MODE_30W."
            exit 1
        fi

        if [ ! -f "$BACKUP" ]; then
            sudo jetson_clocks --store "$BACKUP"
        fi

        sudo jetson_clocks

        echo "Performance mode enabled."

        sudo jetson_clocks --show
        ;;

    eco)

        if [ ! -f "$BACKUP" ]; then
            echo "ERROR: Original configuration not found."
            exit 1
        fi

        sudo jetson_clocks --restore "$BACKUP"

        echo "Original clocks restored."

        sudo jetson_clocks --show
        ;;

    status)

        sudo nvpmodel -q
        sudo jetson_clocks --show
        free -h
        ;;

    *)

        echo "Usage: $0 {performance|eco|status}"
        exit 1
        ;;

esac

#!/bin/bash
# Starts the application on Linux and macOS. The first start downloads the packages and builds the interface.
set -e
cd "$(dirname "$0")"

if ! command -v uv > /dev/null; then
    echo "The package manager uv is missing: https://docs.astral.sh/uv/getting-started/installation/"
    exit 1
fi

if [ ! -d python_engine/.venv ]; then
    echo "[1/3] Installing the Python packages..."
    uv sync --project python_engine
fi

# The stored program in java_brain/target contains the window library for Windows only.
program=java_brain/target-unix/java_brain-1.0-SNAPSHOT.jar
if [ ! -f "$program" ]; then
    if ! command -v javac > /dev/null && [ ! -x "$JAVA_HOME/bin/javac" ]; then
        echo "The first start needs a Java Development Kit (JDK) of version 17 or newer. A runtime (JRE) is not enough."
        exit 1
    fi
    echo "[2/3] Building the interface for this system..."
    ./mvnw -q -f java_brain/pom.xml package -Dbuild.folder=target-unix
fi

echo "[3/3] Starting the interface..."
exec java -jar "$program"

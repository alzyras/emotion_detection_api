import uvicorn


def main() -> None:
    uvicorn.run(
        "detect_emotion_service.server:app",
        host="0.0.0.0",
        port=8500,
        reload=False,
        workers=1,
        log_level="info",
    )


if __name__ == "__main__":
    main()



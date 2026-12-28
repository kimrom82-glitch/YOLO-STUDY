# YOLO-STUDY

사진 한 장을 `yolo26n`(박스)과 `yolo26n-seg`(박스+마스크)로 분석하고, conf 0.25와 0.50의 결과를 나란히 비교하는 로컬 웹 서비스입니다. 추론은 CPU에서 `imgsz=640`으로 실행합니다.

## 설치 (Windows PowerShell)

[uv](https://docs.astral.sh/uv/)가 필요합니다. 프로젝트 폴더에서 실행하세요.

```powershell
uv venv --python 3.12 "$HOME\.venvs\yolo-service"
uv pip install --python "$HOME\.venvs\yolo-service\Scripts\python.exe" -r requirements.txt
mkdir models
curl.exe -fL -o models/yolo26n.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt
curl.exe -fL -o models/yolo26n-seg.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt
```

## 실행

`start.bat`을 더블클릭하거나 아래 명령을 실행한 뒤 http://127.0.0.1:5000 을 엽니다.

```powershell
& "$HOME\.venvs\yolo-service\Scripts\python.exe" app.py
```

JPG, PNG, WEBP, HEIC 사진을 50MB까지 넣을 수 있습니다.

## 저장 결과

실행할 때마다 `outputs/yolo/<실행시각>/`에 저장합니다.

- 원본 사진, 모델·conf별 결과 이미지와 박스 좌표 JSON
- `masks/`: 원본 해상도의 마스크 PNG
- `code/`: 실행한 코드 사본
- `manifest.json`: 입력 파일, 모델·패키지 버전, 실행 위치, 설정

사진, 결과, 모델 파일은 `.gitignore`로 저장소에서 제외합니다.

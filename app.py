import json
import os
import time
from typing import Literal, Optional
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
import requests

app = FastAPI(title="초록 정령 공방 AI API")

# 팀원분의 웹 시안(Claude Artifact / React 등)에서 API를 호출할 수 있도록 허용
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 클라우드 환경변수에서 API 키 불러오기 (코드에 직접 적지 않음!)
PLANTNET_API_KEY = os.getenv("PLANTNET_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


# --- 출력 JSON 규격 ---
class TaxonomySpec(BaseModel):
    order: str
    family: str
    genus: str


class ModulesSpec(BaseModel):
    body: str
    head: str
    leaf: str


class PaletteSpec(BaseModel):
    body: str
    head: str
    accent: str


class IndividualSpec(BaseModel):
    seed: int
    scale: float
    lean: float
    leafDelta: int


class OverridesSpec(BaseModel):
    body: Optional[str] = None
    head: Optional[str] = None
    leaf: Optional[str] = None


class WorkshopSpiritSpec(BaseModel):
    species: str
    latin: str
    taxonomy: TaxonomySpec
    confidence: Literal["종까지 확실", "과까지만 확실", "목까지만 확실"]
    modules: ModulesSpec
    palette: PaletteSpec
    season: Literal["spring", "summer", "autumn", "winter"]
    individual: IndividualSpec
    overrides: OverridesSpec


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "message": "초록 정령 공방 AI 서버가 정상 작동 중입니다!",
    }


@app.post("/analyze", response_model=WorkshopSpiritSpec)
async def analyze_plant(file: UploadFile = File(...)):
    if not PLANTNET_API_KEY or not GEMINI_API_KEY:
        raise HTTPException(
            status_code=500, detail="서버에 API 키가 설정되지 않았습니다."
        )

    image_bytes = await file.read()
    mime_type = file.content_type or "image/jpeg"

    # 1. Pl@ntNet API 호출
    url = f"https://my-api.plantnet.org/v2/identify/all?api-key={PLANTNET_API_KEY}"
    files = [("images", (file.filename or "plant.jpg", image_bytes, mime_type))]
    res = requests.post(
        url, files=files, data={"organs": ["auto"]}, timeout=15
    )
    res.raise_for_status()
    result = res.json()

    top_match = result["results"][0]
    species_info = top_match["species"]
    plant_info = {
        "scientific_name": species_info.get(
            "scientificNameWithoutAuthor", "Unknown"
        ),
        "family": species_info.get("family", {})
        .get("scientificNameWithoutAuthor", "unknown")
        .lower(),
        "genus": species_info.get("genus", {})
        .get("scientificNameWithoutAuthor", "unknown")
        .lower(),
        "score": top_match["score"],
    }

    # 2. Gemini VLM 호출
    client = genai.Client(api_key=GEMINI_API_KEY)
    system_instruction = """
    너는 '초록 정령 공방' 웹 서비스의 AI 데이터 변환 엔진이야.
    입력된 식물 사진과 Pl@ntNet 분류 결과를 바탕으로 프론트엔드 Three.js 모듈 조립용 JSON 스펙을 생성해.
    - 민들레속(taraxacum)은 species="민들레", latin="Taraxacum"으로 통합 매핑.
    - palette는 사진 속 실제 색감(꽃 vs 홀씨 등)을 반영해 Hex 코드로 출력.
    - individual의 scale(0.85~1.20), lean(-0.25~0.25), leafDelta(-2~3)를 사진 구도에 맞게 산출.
    - overrides는 기본 null로 설정.
    """

    models_to_try = [
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.1-pro-preview",
    ]
    response = None

    for _ in range(3):
        for model_name in models_to_try:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(
                            data=image_bytes, mime_type=mime_type
                        ),
                        f"Pl@ntNet 분석 결과: {json.dumps(plant_info, ensure_ascii=False)}",
                    ],
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_schema=WorkshopSpiritSpec,
                        temperature=0.2,
                    ),
                )
                break
            except Exception:
                time.sleep(2)
        if response:
            break

    if not response:
        raise HTTPException(status_code=503, detail="Gemini 모델 응답 지연")

    spec = WorkshopSpiritSpec.model_validate_json(response.text)

    # 안전장치 Clamping
    spec.individual.scale = round(
        max(0.85, min(1.20, spec.individual.scale)), 2
    )
    spec.individual.lean = round(max(-0.25, min(0.25, spec.individual.lean)), 2)
    spec.individual.leafDelta = max(-2, min(3, spec.individual.leafDelta))

    return spec
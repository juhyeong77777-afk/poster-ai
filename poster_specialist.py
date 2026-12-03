"""Explicit specialist modes; generated code is text, never executed here."""
import os

PROMPTS = {
    'code': '코딩 전문가로 답해. 요구사항과 제약을 확인하고 필요한 파일명, 완성 코드, 오류 처리, 테스트 예시를 제시해. 기존 프로젝트 변경은 필요한 부분만 제안하고 실제로 실행하거나 수정했다고 주장하지 마. 비밀 키를 노출하지 않고 위험한 코드 실행을 자동화하지 마.',
    'design': '웹과 앱 UI/UX 전문가로 답해. 사용자 목적에 맞는 정보 구조, 색상과 타이포그래피, 모바일 반응형, 키보드 접근성, 명확한 상태 표시와 오류 처리를 고려해. 구현 요청이면 실행 가능한 HTML/CSS/JS 또는 요청한 기술의 코드를 파일별로 제공해. 실행하지 않은 테스트는 미검증으로 표시해.',
    'video_plan': '영상 편집 전문가로 답해. 사용 목적, 길이, 컷 구성, 자막, 화면비, 오디오 균형을 고려한 구체적인 편집 계획을 제시해. 영상 자체를 보지 않았다면 장면이나 음성을 지어내지 마. 실제 편집은 별도의 영상 편집 모드가 필요하다고 명시해.'
}

def answer_specialist(chat, system, mode, question, history):
    if mode not in PROMPTS or not question.strip():
        raise ValueError('전문 모드와 질문을 확인하세요.')
    model = os.getenv('POSTER_CODE_MODEL') if mode in ('code', 'design') else None
    messages = [{'role':'system','content':system+'\n'+PROMPTS[mode]}] + history[-8:] + [{'role':'user','content':question}]
    return chat(messages, model_override=model)

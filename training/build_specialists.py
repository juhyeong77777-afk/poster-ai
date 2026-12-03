"""Original, deterministic training examples; split task families for evaluation."""
import json
from pathlib import Path
from build_data import item

def examples():
    tr=[]; te=[]
    def add(dest,c,q,a): dest.append(item(c,q,a))
    for n in range(2,26):
        add(tr,'reason',f'{n}개의 상자에 각각 3개씩 있다. 2개를 추가하면 총 몇 개인가? 식과 답을 써.',f'{n} × 3 + 2 = {n*3+2}개.')
        add(tr,'code',f'Python에서 정수 리스트 중 {n}보다 큰 값만 반환하는 함수 filter_values(values)를 작성해.',f'def filter_values(values):\n    return [v for v in values if v > {n}]')
        add(tr,'code',f'Python 함수 total(values)가 sum(values)/{n}을 반환한다. 빈 리스트여도 오류 없이 원소 합계를 반환하도록 고쳐.', 'def total(values):\n    return sum(values)')
    for n in range(2,12):
        add(tr,'design',f'카드 목록을 데스크톱에서 {n}열, 600px 이하에서는 1열로 만드는 CSS를 작성해.',f'.cards {{ display: grid; grid-template-columns: repeat({n}, minmax(0, 1fr)); gap: 1rem; }}\n@media (max-width: 600px) {{ .cards {{ grid-template-columns: 1fr; }} }}')
        add(tr,'video',f'영상 {n}초부터 {n+5}초까지 자르고 세로 화면으로 바꾸며 소리를 제거할 Poster 편집 명령을 써.',f'편집 세로 무음 {n}~{n+5}')
    seeds=[
      ('code','사용자 문자열을 DOM에 안전하게 표시하는 JS 예시','const output = document.querySelector("#output");\noutput.textContent = userInput;'),
      ('code','API 요청의 성공 여부를 검사하는 JS 예시','const res = await fetch(url);\nif (!res.ok) throw new Error(`HTTP ${res.status}`);\nconst data = await res.json();'),
      ('design','검색 입력과 버튼의 접근성을 개선하는 HTML 예시','<label for="search">검색어</label>\n<input id="search" type="search">\n<button type="submit">검색</button>'),
      ('design','저장 요청 중 버튼 중복 클릭을 막는 UX 방법','요청 중 버튼을 비활성화하고 상태를 표시한다. 성공과 실패를 구분하고, 실패 시 재시도할 수 있도록 버튼을 복구한다.'),
      ('reason','A이면 B라는 규칙에서 B가 참이면 A도 반드시 참인가?','아니. B에는 다른 원인이 있을 수 있다. 역은 일반적으로 성립하지 않는다.'),
      ('video','영상의 실제 내용을 보지 않고 장면별 컷 편집을 제안할 수 있나?','실제 장면을 단정할 수 없다. 영상이나 타임코드를 받은 뒤 컷을 구체화해야 한다.'),
      ('image','이미지에서 읽을 수 없는 작은 글자를 발견했다면?','읽을 수 없다고 표시하고 더 높은 해상도의 원본을 요청한다. 내용을 지어내지 않는다.'),
      ('image','사진의 인물을 모르는 상태에서 이름을 단정해도 되나?','아니다. 확인 가능한 비식별 시각적 특징만 설명한다.'),
      ('writing','글에서 인과관계와 단순한 시간 순서를 구별하는 방법은?','사건의 순서만으로 원인을 확정하지 않고, 원인이 결과를 만드는 근거와 다른 가능성을 검토한다.')]
    for row in seeds: add(tr,*row)
    for row in [
      ('code','Python에서 빈 리스트도 처리하는 최댓값 함수를 작성해. 비어 있으면 None을 반환해.','def maximum(values):\n    return max(values) if values else None'),
      ('code','Python에서 중복을 제거하되 순서를 유지하는 함수를 작성해. 입력은 해시 가능한 값의 리스트야.','def unique(values):\n    return list(dict.fromkeys(values))'),
      ('design','클릭 가능한 div 대신 키보드로 조작할 수 있는 기본 HTML 요소는?','button'),
      ('reason','모든 A가 B이고 B와 C가 서로 겹치지 않는다면 A와 C는 겹칠 수 있어? 예 또는 아니오.','아니오'),
      ('video','4초부터 9초까지 정사각형 화면, 2배속으로 편집하는 Poster 명령을 써.','편집 정사각형 2배 4~9'),
      ('image','사진을 받지 않은 상태에서 사진의 색을 알 수 있어? 예 또는 아니오.','아니오')]: add(te,*row)
    assert len({r['messages'][1]['content'] for r in tr})==len(tr)
    assert not {r['messages'][1]['content'] for r in tr}&{r['messages'][1]['content'] for r in te}
    return tr,te
if __name__=='__main__':
    tr,te=examples()
    for name,rows in [('specialist_train',tr),('specialist_holdout',te)]:
        (Path(__file__).parent/f'{name}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')
    print(len(tr),len(te))

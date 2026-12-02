#!/usr/bin/env python3
"""Builds figures/stack_report/report.html (same layout as the relay report) from results/stack_grid.csv.
Render: google-chrome --headless=new --no-pdf-header-footer --print-to-pdf=stack_report.pdf report.html"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
relay = (ROOT / "figures/relay_report/report.html").read_text()
head = relay[:relay.index("<body>")].replace("<title>큐브 릴레이 실험 정리</title>", "<title>교대 쌓기 실험 정리</title>")
G = list(csv.DictReader(open(ROOT / "results/stack_grid.csv", encoding="utf-8-sig")))
MEM = ["기억 없음", "관절 1초", "관절 2초", "관절 3초", "관절 4초", "관절 8초", "이미지 1초", "이미지 2초", "이미지 3초", "이미지 4초"]
ST = ["없음", "단계 입력", "단계 분할"]


def cell(v, vmax):
    t = min(1, v / vmax)
    r, g, b = int(255 - t * 224), int(255 - t * 160), int(255 - t * 87)
    return f'<td class="cell" style="background:rgb({r},{g},{b});color:{"#fff" if t >= 0.6 else "#1d2733"}">{v:g}</td>'


def grid(key, vmax, title):
    rows = []
    for mem in MEM:
        grp, lab = ("없음", "기억 없음") if mem == "기억 없음" else mem.split()
        span = {"없음": 1, "관절": 5, "이미지": 4}[grp]
        g = f'<th class="rg" rowspan="{span}">{grp}</th>' if mem in ("기억 없음", "관절 1초", "이미지 1초") else ""
        vals = [float(next(r[key] for r in G if r["memory"] == mem and r["stage"] == st)) for st in ST]
        rows.append(f"<tr>{g}<th class='rl'>{lab}</th>{''.join(cell(v, vmax) for v in vals)}</tr>")
    return (f'<table class="grid g2"><tr><th colspan="3" class="corner">{title}</th></tr>'
            '<tr><th colspan="2" class="corner">기억 ＼ 단계 정보</th><th>없음</th><th>단계 입력</th><th>단계 분할</th></tr>'
            + "".join(rows) + "</table>")


body = f'''<body>
<h1>두 번째 과제: 교대 쌓기<br>과제 진행 정보 제공 방식에 따른 모방학습 정책의 성능·자원 효율 비교</h1>
<div class="sub">실험 정리 · 2026년 11월 9일 · 시뮬레이션(Isaac Sim 5.1 / Isaac Lab 2.3) · 첫 번째 과제(큐브 릴레이)와 같은 방법·같은 양식</div>

<div class="tldr">
<b>한 줄 요약.</b> 두 팔이 번갈아 큐브를 쌓았다 내리는 6단계 과제에서 기본 정책(ACT)은 <b>5%</b>만 성공한다.
실패의 대부분은 반복 장면의 헷갈림이 아니라 <b>쌓기·집기 실패</b>다. <b>2~3초 분량의 과거 기억</b>을 주면 75~88%가 되고,
효율이 가장 높은 것은 이번에도 <b>모델 1개 + 관절 기억(3~4초)</b>과 <b>단계 입력 + 짧은 기억</b>(효율 104~109)이다.
단계별 정책 6개로 나누는 방식은 기억 길이에 덜 민감해 최고 89%를 내지만 학습 비용이 약 4배다.
</div>

<h2>1. 왜 두 번째 과제인가</h2>
<p>첫 번째 과제(큐브 릴레이)는 반복 장면에서 <b>"어느 팔이 움직일지"</b>가 갈렸고, 단서("직전에 누가 움직였나")가 몇 초 안에 있었다.
두 번째 과제는 같은 구조(반복 장면, 같은 진행 정보 방식 30가지)를 유지하면서 <b>단서의 종류와 조작 방식</b>을 바꿔 첫 번째 결론을 다시 점검한다.</p>
<table>
  <tr><th class="l" style="width:22%"></th><th class="l">큐브 릴레이 (1번)</th><th class="l">교대 쌓기 (2번)</th></tr>
  <tr><td class="l">조작</td><td class="l">큐브 1개 옮기기</td><td class="l">큐브 3개를 쌓고 내리기 (최대 2층)</td></tr>
  <tr><td class="l">단계 / 팔 순서</td><td class="l">4단계, 왼 → 오 → 오 → 왼</td><td class="l">6단계, 왼 → 오 → 왼 → 오 → 왼 → 오</td></tr>
  <tr><td class="l">반복 장면</td><td class="l">1쌍: 다음에 <b>어느 팔</b>이 움직일지가 다름</td><td class="l">2쌍: 같은 팔이 <b>무엇을 집을지</b>가 다름 (자리의 큐브 vs 탑의 큐브)</td></tr>
</table>

<h3>과제: 교대 쌓기 (양팔 ROBOTIS OMX-F)</h3>
<p>받침대 가운데 선 위에 10cm 간격으로 자리 M1, 탑 자리, M2가 있다. 시작 높이는 (M1·탑·M2) = (1·0·2).
① 왼팔 M1→탑 ② 오른팔 M2 위→탑 2층 ③ 왼팔 M2→M1 ④ 오른팔 M1→M2 ⑤ 왼팔 탑 위→M2 위 ⑥ 오른팔 탑→M1.
마지막에 시작 배치로 돌아와 0.5초 멈추면 성공이다. ②와 ④, ①과 ⑤ 직후의 장면이 같다.</p>
<figure>
  <img src="fig1_task.png" style="width:100%">
  <figcaption>그림 1. 학습된 정책(단계 입력 + 이미지 기억 3초)이 성공한 에피소드의 단계별 정지 장면(관찰용 카메라). 정책 입력은 릴레이와 같은 탑뷰 160×96 화면이다.</figcaption>
</figure>

<h2>2. 실험 방법 (첫 번째 과제와 다른 점만)</h2>
<table>
  <tr><th class="l" style="width:22%">항목</th><th class="l">내용</th></tr>
  <tr><td class="l">정책 입력·모델</td><td class="l">릴레이와 동일 (탑뷰 카메라 160×96 + 관절 14개, ACT 약 49M 파라미터)</td></tr>
  <tr><td class="l">시연 데이터</td><td class="l">스크립트 전문가 시연 300개(+검증 10개). 전문가 성공률 85% (368회 중 314회)</td></tr>
  <tr><td class="l">학습</td><td class="l">에피소드가 릴레이의 1.6배라, 데이터를 보는 횟수를 맞춤: 정책 1개짜리 방법 45k 스텝, 단계별 정책 30k 스텝</td></tr>
  <tr><td class="l">평가</td><td class="l">100 에피소드, 모든 방법 같은 시작 조건, 제한 시간 160초, 멈춤 감지 재시도 (릴레이와 동일)</td></tr>
  <tr><td class="l">단계 추정기</td><td class="l">릴레이와 같은 집게 규칙, 놓는 순서만 왼오왼오왼오. 시연 310개에서 단계 전환 1,860번 중 1,858번(99.9%), 정책 실행 중 일치율 79~98%</td></tr>
  <tr><td class="l">배치 조정</td><td class="l">두 팔이 모두 안정적으로 닿도록 로봇 받침을 2.5cm씩 안쪽으로, 탑은 최대 2층 (3층은 손목이 크게 비틀려 탑을 침)</td></tr>
</table>

<div class="keep"><h2>3. 결과</h2>
<h3>3.1 기억 길이와 단계 정보에 따른 성공률</h3>
<figure>
  <img src="fig2_memory.png" style="width:100%">
  <figcaption>그림 2. 기억이 없으면 모든 방식이 3~7%로 실패한다. 정책 1개짜리(회색·빨강)는 기억 2~3초에서 가장 높고, 너무 짧거나 길면 떨어진다.
  단계 분할(주황)은 기억이 있으면 길이와 거의 상관없이 76~89%다.</figcaption>
</figure></div>

<div class="keep"><h3>3.2 한눈에 보기: 기억 × 단계 정보 (30가지 전부)</h3>
<p>왼쪽은 성공률(%, 100 에피소드), 오른쪽은 효율(학습 GPU 1시간당 성공률)이다. 진할수록 높다.</p>
<div class="two" style="gap:8px">
{grid("success", 100, "성공률 (%)")}
{grid("efficiency", 120, "효율 (학습 GPU 1시간당 성공률)")}
</div>
<div class="two" style="margin-top:4px; grid-template-columns: 0.95fr 1.05fr">
<div>
<b>읽는 법</b>
<ul class="small">
  <li><b>첫 행(3~7%)</b>: 기억이 없으면 단계 정보가 있어도 실패한다.</li>
  <li><b>첫 두 열</b>: 정책 1개짜리는 2~3초에서 최고, 1초·8초·이미지 4초에서 크게 떨어진다.</li>
  <li><b>셋째 열</b>: 단계 분할은 기억 길이에 강하다 (관절 1초만 39%).</li>
  <li><b>효율</b>: 단계 분할 열은 학습이 약 4배라 모든 칸이 30 아래.</li>
  <li>칸마다 ±8%p 정도 흔들리므로 75~89% 칸들은 같은 상위권으로 본다.</li>
</ul>
</div>
<div>
<b>자원 (묶음별)</b>
<table class="small" style="margin-top:2px">
  <tr><th class="l">묶음</th><th style="white-space:nowrap">모델 수</th><th>파라미터</th><th style="white-space:nowrap">학습 시간</th></tr>
  <tr><td class="l">관절 기억 · 단계 입력</td><td>1</td><td>50M</td><td>43분</td></tr>
  <tr><td class="l">이미지 기억 포함</td><td>1</td><td>49M</td><td>50분</td></tr>
  <tr><td class="l">단계 분할 + 관절 기억</td><td>6</td><td>296M</td><td>166분</td></tr>
  <tr><td class="l">단계 분할 + 이미지 기억</td><td>6</td><td>296M</td><td>191분</td></tr>
</table>
<p class="small muted" style="margin:1px 0">추론 지연은 모두 약 4.5ms(1환경). 단계 번호 입력의 추가 비용은 측정 오차 이하.</p>
</div>
</div>
<div class="tldr" style="margin-top:4px"><b>가장 효율적인 선택:</b> 관절 기억 4초 (79%, 효율 109), 단계 입력 + 관절 3초 또는 이미지 3초 (76~88%, 효율 105).
<b>가장 높은 성공률:</b> 단계 분할 + 이미지 기억 4초 (89%, 효율 28), 단계 입력 + 이미지 기억 3초 (88%, 효율 105).</div>
</div>

<div class="two">
<figure style="margin-top:0">
  <img src="fig3_stages.png" style="width:100%">
  <figcaption>그림 3. 각 단계를 끝낸 에피소드 비율. 기억 없는 방법들은 ②(쌓기)나 ⑥(탑의 마지막 큐브 옮기기)에서 크게 떨어진다.</figcaption>
</figure>
<div>
<h3 style="margin-top:0">3.3 실패 원인</h3>
<ul>
  <li><b>헷갈림은 거의 없다.</b> 기억 없음·1초 기억에서만 6~7%, 나머지는 0%. 릴레이(기본 77%)와 가장 크게 다른 점이다.</li>
  <li><b>실패의 대부분은 분실</b>(쌓기·집기 실패, 기본 66%). 쌓은 큐브가 미끄러지거나, 집다가 큐브를 쳐서 떨어뜨린다.</li>
  <li><b>⑥의 급락</b>(단계 입력 51% → 7%)은 판단이 아니라 조작 실패다. 단계 추정은 정확했지만 오른팔이 탑 자리 큐브를 집다가 튕겨 냈다.</li>
  <li>기억은 "단계 안에서 어디쯤인지"를 알려 줘 집기·쌓기 정밀도를 높이는 것으로 보인다 (릴레이와 같은 해석).</li>
</ul>
</div>
</div>

<div class="keep"><h3>3.4 자원 대비 성공률</h3>
<figure>
  <img src="fig4_cost.png" style="width:90%">
  <figcaption>그림 4. 30가지 조합 전부를 학습 비용 묶음별로 나눈 성공률. 모델 1개짜리 묶음(43~50분)에서 이미 88%까지 나오고,
  단계 분할(166~191분)은 고르게 높지만 비용이 약 4배다.</figcaption>
</figure></div>

<h2>4. 두 과제 비교와 결론</h2>
<table>
  <tr><th class="l" style="width:22%"></th><th class="l">큐브 릴레이</th><th class="l">교대 쌓기</th></tr>
  <tr><td class="l">기본 정책의 실패 원인</td><td class="l">헷갈림 77%</td><td class="l">조작 실패 (분실 66%), 헷갈림 7%</td></tr>
  <tr><td class="l">단계 정보만</td><td class="l">1% → 31%</td><td class="l">5% → 3~7% (효과 없음)</td></tr>
  <tr><td class="l">최고 성공률</td><td class="l">단계 입력 + 이미지 4초 93%</td><td class="l">단계 분할 + 이미지 4초 89%</td></tr>
  <tr><td class="l">효율 1위</td><td class="l">관절 기억 4초</td><td class="l">관절 기억 4초</td></tr>
  <tr><td class="l">기억 길이</td><td class="l">2초 이상이면 대체로 유지</td><td class="l">2~3초 최적, 너무 길면 하락</td></tr>
  <tr><td class="l">단계 분할</td><td class="l">이득 없이 비용만 4배</td><td class="l">기억 길이에 강해지지만 비용 약 4배</td></tr>
</table>
<ul>
  <li><b>두 과제 모두에서 "몇 초 분량의 관절 기억"이 가장 효율적인 진행 정보 제공 방식이다.</b> 모델 1개, 추가 비용 거의 없음.</li>
  <li><b>기억 없이는 두 과제 모두 실패한다.</b> 다만 실패 이유는 과제마다 다르다: 반복 장면 헷갈림(릴레이) 또는 조작 정밀도(쌓기).</li>
  <li><b>단계 정보의 역할은 과제에 따라 다르다.</b> 헷갈림이 큰 과제에서는 짧은 기억을 보완하고(릴레이), 조작이 어려운 과제에서는 단계별로 나눌 때 성능을 고르게 만든다(쌓기). 어느 쪽이든 비용 대비 이득은 기억보다 작다.</li>
  <li><b>기억 길이에는 과제마다 적정값이 있다.</b> 쌓기에서는 8초 관절 기억, 4초 이미지 기억이 오히려 성능을 떨어뜨렸다.</li>
</ul>

<div class="two">
<div>
<h3>진행 중 바로잡은 점</h3>
<ul class="small">
  <li>자리 4곳·3층 탑으로 시작 → 팔이 닿지 않거나 탑을 쳐서, 자리 3곳(10cm 간격)·최대 2층으로 변경</li>
  <li>로봇 받침을 5cm 당기자 너무 가까운 큐브를 튕겨 냄 → 2.5cm로 조정</li>
  <li>2층 큐브는 6mm 위를 잡고, 쌓을 때는 천천히 4mm까지 내려 놓도록 전문가 수정</li>
</ul>
</div>
<div>
<h3>한계</h3>
<ul class="small">
  <li>시뮬레이션 전용, 과제 2종</li>
  <li>전문가 성공률 85%로 릴레이(88%)보다 낮음 (쌓기 정밀도)</li>
  <li>격자표는 칸마다 학습 1회·100 에피소드 → 상위 칸 시드 반복은 아직</li>
  <li>탑뷰 160×96에서는 큐브 2층과 1층이 잘 구분되지 않음 (높이 정보 부족)</li>
</ul>
</div>
</div>

</body>
</html>
'''
(OUT / "report.html").write_text(head + body, encoding="utf-8")
print("report.html written")

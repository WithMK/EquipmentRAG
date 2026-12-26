"use strict";

function renderDiagnostics(report, result, {text, pair, pct, num, names, date}) {
  const s = result.summary, ranked = s.profiles.reranked, old = s.previous;
  const ms = v => v == null ? "–" : num(v) + " ms";
  const mib = v => v == null ? "–" : num(v) + " MiB";
  const card = title => {
    const el = text("div", "", "summary");
    el.append(text("h4", title));
    return el;
  };
  const add = (...cards) => {
    const row = text("div", "", "pair diag-row");
    row.append(...cards);
    report.append(row);
  };
  const header = text("div", "", "toolbar");
  header.append(text("b", names[s.ranker] + " · 식별자 12문항 × " + s.rounds + "회"),
    text("span", s.warnings.length ? "확인 필요" : "진단 통과", "pill " + (s.warnings.length ? "failed" : "ready")));
  report.append(header, text("p", date(result.finished) + " · 임시 색인 · 모델 로딩과 색인 시간을 검색 시간에서 제외했습니다."));
  const warnings = {
    quality: "기대 근거 또는 보류 판단이 다른 문항이 있습니다. 하단 실패 문항을 확인하세요.",
    regression: "재정렬 후 순위나 근거가 나빠진 문항이 있습니다.",
    growth: "회차마다 GPU 할당량이 증가했습니다. 다른 작업을 멈춘 뒤 5회 시험으로 다시 확인하세요.",
    history: "비교용 집계 저장에 실패했습니다. 실행 폴더의 쓰기 권한을 확인하세요.",
    answer: "LLM 답변 검증을 통과하지 못했습니다. 답변 검증 결과를 확인하세요."
  };
  for (const role of ["embedding", "reranker"]) {
    const title = role === "embedding" ? "BGE-M3" : names[s.ranker];
    warnings[role + "_memory"] = title + " 메모리 부족 또는 CPU 전환이 감지됐습니다.";
    warnings[role + "_gpu"] = title + " GPU 실행 장치와 메모리 한도를 확인하세요.";
    warnings[role + "_load"] = title + " 로딩 횟수가 예상과 다릅니다.";
    warnings[role + "_unused"] = title + " 호출 기록이 없습니다.";
  }
  for (const key of s.warnings) report.append(text("p", warnings[key] || key, "issue"));

  add(...["hybrid", "reranked"].map(mode => {
    const metrics = s.profiles[mode], stages = s.stages[mode];
    const block = card(mode === "hybrid" ? "Hybrid" : "Hybrid + " + names[s.ranker]);
    pair(block, "통과 / 전체", (metrics.cases - metrics.failed) + " / " + metrics.cases);
    pair(block, "첫 결과 적중률", pct(metrics.hit_at_1));
    pair(block, "필수 근거 전달률", pct(metrics.context_recall));
    pair(block, "보류 판단 성공률", pct(metrics.hold_pass_rate));
    pair(block, "평균 근거 토큰 · 추정", metrics.mean_context_tokens == null ? "–" : num(Math.round(metrics.mean_context_tokens)));
    pair(block, "검색부터 근거 전달까지 P95", ms(metrics.p95_context_ms));
    pair(block, "질문 임베딩 호출 / 문항 수", num(stages.embedding_calls) + " / " + num(metrics.cases));
    pair(block, "평균 임베딩", ms(stages.embedding_ms));
    pair(block, "평균 검색·근거 구성", ms(stages.retrieval_ms));
    pair(block, "평균 재정렬", mode === "hybrid" ? "–" : ms(stages.reranker_ms));
    return block;
  }));
  pair(report, "재정렬 후 개선 / 회귀", s.rerank_comparison.improvements + " / " + s.rerank_comparison.regressions);
  if (old) {
    const prior = card("직전 진단과 비교 · 재정렬 결과");
    prior.append(text("p", names[old.ranker] + " " + old.rounds + "회 → " + names[s.ranker] + " " + s.rounds + "회"));
    pair(prior, "첫 결과 적중률", pct(old.hit_at_1) + " → " + pct(ranked.hit_at_1));
    pair(prior, "필수 근거 전달률", pct(old.recall) + " → " + pct(ranked.context_recall));
    pair(prior, "근거 전달 P95", ms(old.p95_ms) + " → " + ms(ranked.p95_context_ms));
    const stage = s.stages.reranked;
    if (old.embedding_calls != null && old.cases > 0) {
      pair(prior, "문항당 임베딩 호출", num(old.embedding_calls / old.cases) + " → " + num(stage.embedding_calls / ranked.cases));
    }
    if (old.embedding_ms != null) pair(prior, "평균 임베딩", ms(old.embedding_ms) + " → " + ms(stage.embedding_ms));
    if (old.mean_context_tokens != null && ranked.mean_context_tokens != null) {
      pair(prior, "평균 근거 토큰 · 추정", num(Math.round(old.mean_context_tokens)) + " → " + num(Math.round(ranked.mean_context_tokens)));
    }
    report.append(prior);
  }
  add(...["embedding", "reranker"].map(role => {
    const m = s.models[role];
    const block = card(role === "embedding" ? "BGE-M3" : names[s.ranker]);
    pair(block, "요청 → 실행", (m.requested_device || "자동") + " → " + (m.device || "자동"));
    pair(block, "로딩 시간", m.warm ? "기존 모델 재사용" : ms(m.load_ms));
    pair(block, "신규 / 누적 로딩", m.new_loads + " / " + m.load_count);
    pair(block, "메모리 부족 · 이번 시험", num(m.new_oom));
    if (m.fallback) pair(block, "CPU 전환", m.fallback);
    if (m.effective_limit_mib) pair(block, "프로세스 공유 한도", mib(m.effective_limit_mib));
    return block;
  }));
  const mem = s.memory;
  const memory = card("GPU 메모리");
  pair(memory, "CUDA 0 여유량 · 전 → 후", mib(mem.before.free_mib) + " → " + mib(mem.after.free_mib));
  pair(memory, "CUDA 0 관측 최대 사용량", mib(mem.sampled_peak_used_mib));
  for (const [gpu, v] of Object.entries(mem.after.devices)) {
    const live = mem.rounds.map(r => num(r.devices[gpu]?.allocated_mib));
    pair(memory, "CUDA " + gpu + " 회차별 할당량 (MiB)", live.join(" → "));
    const series = mem.rounds.map(r => num(r.devices[gpu]?.reserved_mib));
    pair(memory, "CUDA " + gpu + " 회차별 예약량 (MiB)", series.join(" → "));
    pair(memory, "CUDA " + gpu + " 프로세스 최대 예약량", mib(v.peak_reserved_mib));
  }
  memory.append(text("p", "관측 최대 사용량은 각 단계에서 확인한 GPU 전체 수치입니다. 최대 예약량은 실행기 시작 이후 PyTorch 누적값입니다."));
  const a = s.answer, llm = card("LLM 답변 검증");
  const status = {off: "사용 안 함", passed: "형번·인용 통과", failed: "형번 또는 인용 오류",
    unavailable: "서버 연결과 모델명을 확인하세요.", provider_error: "LLM 응답과 서버 설정을 확인하세요.",
    budget: "슬롯과 입력 예산을 확인하세요.", no_evidence: "근거 부족으로 생성을 보류했습니다."};
  pair(llm, "AX12 모의 문항", status[a.status]);
  if (a.status !== "off") {
    pair(llm, "LLM 요청 시간", ms(a.llm_ms));
    pair(llm, "근거 토큰 · 추정", num(a.evidence_tokens));
    pair(llm, "입력 / 출력 토큰", num(a.prompt_tokens) + " / " + num(a.completion_tokens));
    llm.append(text("p", "서버가 제공하지 않은 수치는 – 로 표시합니다."));
  }
  add(memory, llm);
  if (result.failures.length) {
    const issues = document.createElement("details");
    issues.append(text("summary", "실패 문항과 조치 방법 · " + result.failures.length + "건"));
    const unique = new Set(result.failures.map(f => names[f.mode] + " · " + f.case + "　" + f.reasons.join(" ")));
    for (const line of unique) issues.append(text("p", line));
    report.append(issues);
  }
}

/**
 * ScruTune Frontend Application
 * Calibrated, Explainable & Mood-Aware Song Recommendation Studio
 */

(() => {
  'use strict';

  /* ==================== CONSTANTS & STATE ==================== */
  const MOOD_PRESETS = {
    any: { label: 'Any Mood', valence: null, energy: null },
    energetic: { label: 'Energetic', valence: 0.65, energy: 0.88 },
    happy: { label: 'Happy', valence: 0.85, energy: 0.72 },
    calm: { label: 'Calm / Chill', valence: 0.68, energy: 0.25 },
    melancholic: { label: 'Melancholic', valence: 0.20, energy: 0.28 },
    focus: { label: 'Focus', valence: 0.45, energy: 0.38 },
  };

  const state = {
    meta: {
      catalog: { total_songs: 0, languages: [], genres: [], moods: [], long_tail_count: 0 },
      users: [],
    },
    activeUserId: null,
    activeProfile: null,
    likedIds: new Set(),
    dislikedIds: new Set(),
    mutedArtists: new Set(),
    selectedLanguages: new Set(),
    selectedGenres: new Set(),
    controls: {
      top_k: 10,
      lambda_mmr: 0.65,
      enable_mmr: true,
      calibration_weight: 0.35,
      enable_calibration: true,
      popularity_penalty: 0.25,
      target_valence: null,
      target_energy: null,
      mood_weight: 0.30,
      seed_song_id: null,
      seed_song_meta: null,
    },
    recommendations: [],
    lastMetrics: null,
    lastTasteDistribution: null,
    calibrationDim: 'genres',
    benchmarks: null,
    charts: {
      calibration: null,
      benchMetrics: null,
      benchKl: null,
    },
    player: {
      song: null,
      isPlaying: false,
      synthEnabled: true,
      progress: 0,
      duration: 30,
      timerId: null,
      audioCtx: null,
      synthTimerId: null,
      activeGain: null,
    },
  };

  /* ==================== DOM UTILITIES ==================== */
  const $ = (id) => document.getElementById(id);

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function getUserId(user) {
    if (!user) return '';
    return String(user.user_id ?? user.id ?? '');
  }

  function getSongId(song) {
    if (!song) return null;
    return song.song_id ?? song.id ?? null;
  }

  function debounce(fn, delayMs) {
    let timer = null;
    return (...args) => {
      clearTimeout(timer);
      timer = setTimeout(() => fn(...args), delayMs);
    };
  }

  function clamp01(val) {
    const num = Number(val);
    if (Number.isNaN(num)) return 0;
    return Math.max(0, Math.min(1, num));
  }

  function formatPct(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return '--';
    const num = Number(val);
    const pct = num <= 1.0001 ? num * 100 : num;
    return `${pct.toFixed(1)}%`;
  }

  function formatNum(val, digits = 3) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return '--';
    return Number(val).toFixed(digits);
  }

  function showToast(message, type = 'info') {
    const container = $('toast-container');
    if (!container) return;
    const toast = el('div', `toast toast-${type}`, message);
    container.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transform = 'translateY(-4px)';
      toast.style.transition = 'opacity 0.2s ease, transform 0.2s ease';
      setTimeout(() => toast.remove(), 220);
    }, 3200);
  }

  async function apiRequest(url, options = {}) {
    const config = {
      headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
      ...options,
    };
    const response = await fetch(url, config);
    let data = null;
    const contentType = response.headers.get('content-type') || '';
    if (contentType.includes('application/json')) {
      data = await response.json();
    } else {
      const text = await response.text();
      data = { message: text };
    }
    if (!response.ok) {
      const errMsg = (data && (data.error || data.message)) || `HTTP ${response.status}`;
      throw new Error(errMsg);
    }
    return data;
  }

  /* ==================== TAB NAVIGATION ==================== */
  function initTabs() {
    const tabButtons = document.querySelectorAll('.nav-tab');
    tabButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        const target = btn.dataset.tab;
        switchTab(target);
      });
    });
  }

  function switchTab(tabName) {
    document.querySelectorAll('.nav-tab').forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    });

    document.querySelectorAll('.view-panel').forEach((panel) => {
      panel.classList.toggle('active', panel.id === `view-${tabName}`);
    });

    if (tabName === 'benchmarks' && !state.benchmarks) {
      loadBenchmarks();
    }
    if (tabName === 'profile' && state.activeUserId) {
      loadProfile(state.activeUserId);
    }
  }

  /* ==================== INITIALIZATION & META ==================== */
  async function loadMeta() {
    try {
      const data = await apiRequest('/api/meta');
      state.meta.catalog = data.catalog || state.meta.catalog;
      state.meta.users = Array.isArray(data.users) ? data.users : [];

      renderCatalogStats();
      renderUserSwitcher();
      renderSearchFilters();

      if (!state.activeUserId && state.meta.users.length > 0) {
        state.activeUserId = getUserId(state.meta.users[0]);
      }

      if (state.activeUserId) {
        $('user-select').value = state.activeUserId;
        await onUserChanged(state.activeUserId);
      } else {
        renderPreferenceChips();
        showToast('No user profiles found. Create a profile to begin!', 'info');
      }
    } catch (err) {
      showToast(`Failed to load catalog metadata: ${err.message}`, 'error');
    }
  }

  function renderCatalogStats() {
    const cat = state.meta.catalog || {};
    const total = Number(cat.total_songs || 0).toLocaleString();
    const longTail = cat.long_tail_count ? ` • ${Number(cat.long_tail_count).toLocaleString()} Indie` : '';
    $('catalog-stats-text').textContent = `${total} Tracks${longTail}`;
  }

  function renderUserSwitcher() {
    const select = $('user-select');
    select.innerHTML = '';
    if (!state.meta.users.length) {
      const opt = el('option', '', 'No profiles');
      opt.value = '';
      select.appendChild(opt);
      return;
    }
    state.meta.users.forEach((user) => {
      const opt = el('option', '', user.display_name || `User ${getUserId(user)}`);
      opt.value = getUserId(user);
      select.appendChild(opt);
    });
    if (state.activeUserId) {
      select.value = state.activeUserId;
    }
  }

  function renderSearchFilters() {
    const langSelect = $('search-lang-filter');
    const genreSelect = $('search-genre-filter');
    const langs = state.meta.catalog.languages || [];
    const genres = state.meta.catalog.genres || [];

    langSelect.innerHTML = '<option value="">All Languages</option>';
    langs.forEach((lang) => {
      const opt = el('option', '', lang);
      opt.value = lang;
      langSelect.appendChild(opt);
    });

    genreSelect.innerHTML = '<option value="">All Genres</option>';
    genres.forEach((genre) => {
      const opt = el('option', '', genre);
      opt.value = genre;
      genreSelect.appendChild(opt);
    });
  }

  /* ==================== USER PROFILE & PREFERENCES ==================== */
  async function onUserChanged(userId) {
    state.activeUserId = String(userId);
    clearAnchorSong(false);
    await loadProfile(state.activeUserId);
    await fetchRecommendations();
  }

  async function loadProfile(userId) {
    if (!userId) return;
    try {
      const profile = await apiRequest(`/api/profile?user_id=${encodeURIComponent(userId)}`);
      state.activeProfile = profile;

      const user = profile.user || {};
      const liked = Array.isArray(profile.liked_songs) ? profile.liked_songs : [];
      const disliked = Array.isArray(profile.disliked_songs) ? profile.disliked_songs : [];
      const muted = Array.isArray(profile.muted_artists) ? profile.muted_artists : [];

      state.likedIds = new Set(liked.map((s) => String(getSongId(s))));
      state.dislikedIds = new Set(disliked.map((s) => String(getSongId(s))));
      state.mutedArtists = new Set(muted.map((m) => (typeof m === 'string' ? m : m.artist || '')));

      state.selectedLanguages = new Set(user.preferred_languages || []);
      state.selectedGenres = new Set(user.preferred_genres || []);

      renderPreferenceChips();
      renderProfileView(profile);
    } catch (err) {
      showToast(`Could not load profile: ${err.message}`, 'error');
    }
  }

  function renderPreferenceChips() {
    const langs = state.meta.catalog.languages || [];
    const genres = state.meta.catalog.genres || [];

    renderChipCloud($('pref-languages'), langs, state.selectedLanguages, () => {
      $('pref-lang-count').textContent = `${state.selectedLanguages.size} selected`;
    });
    $('pref-lang-count').textContent = `${state.selectedLanguages.size} selected`;

    renderChipCloud($('pref-genres'), genres, state.selectedGenres, () => {
      $('pref-genre-count').textContent = `${state.selectedGenres.size} selected`;
    });
    $('pref-genre-count').textContent = `${state.selectedGenres.size} selected`;
  }

  function renderChipCloud(container, items, selectedSet, onToggle) {
    container.innerHTML = '';
    items.forEach((item) => {
      const chip = el('button', 'choice-chip', item);
      chip.type = 'button';
      if (selectedSet.has(item)) chip.classList.add('selected');
      chip.setAttribute('aria-pressed', selectedSet.has(item) ? 'true' : 'false');

      chip.addEventListener('click', () => {
        if (selectedSet.has(item)) {
          selectedSet.delete(item);
          chip.classList.remove('selected');
          chip.setAttribute('aria-pressed', 'false');
        } else {
          selectedSet.add(item);
          chip.classList.add('selected');
          chip.setAttribute('aria-pressed', 'true');
        }
        if (onToggle) onToggle();
      });
      container.appendChild(chip);
    });
  }

  async function applyPreferences() {
    if (!state.activeUserId) return;
    const btn = $('apply-prefs-btn');
    btn.disabled = true;
    try {
      const preferredArtists = (state.activeProfile && state.activeProfile.user && state.activeProfile.user.preferred_artists) || [];
      await apiRequest('/api/profile/preferences', {
        method: 'POST',
        body: JSON.stringify({
          user_id: state.activeUserId,
          preferred_languages: Array.from(state.selectedLanguages),
          preferred_genres: Array.from(state.selectedGenres),
          preferred_artists: preferredArtists,
        }),
      });
      showToast('Preferences saved & taste profile updated', 'success');
      await loadProfile(state.activeUserId);
      await fetchRecommendations();
    } catch (err) {
      showToast(`Failed to save preferences: ${err.message}`, 'error');
    } finally {
      btn.disabled = false;
    }
  }

  /* ==================== 2D MOOD STEERING PAD ==================== */
  function initMoodPad() {
    const canvas = $('mood-pad');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const size = 280;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    ctx.scale(dpr, dpr);

    let isDragging = false;

    const updateFromPointer = (clientX, clientY, triggerRecs) => {
      const rect = canvas.getBoundingClientRect();
      const x = Math.max(0, Math.min(rect.width, clientX - rect.left));
      const y = Math.max(0, Math.min(rect.height, clientY - rect.top));
      const valence = Number((x / rect.width).toFixed(2));
      const energy = Number((1 - y / rect.height).toFixed(2));
      setMoodCoordinates(valence, energy, null, triggerRecs);
    };

    canvas.addEventListener('pointerdown', (e) => {
      isDragging = true;
      canvas.setPointerCapture(e.pointerId);
      updateFromPointer(e.clientX, e.clientY, false);
    });

    canvas.addEventListener('pointermove', (e) => {
      if (!isDragging) return;
      updateFromPointer(e.clientX, e.clientY, false);
    });

    const finishDrag = (e) => {
      if (!isDragging) return;
      isDragging = false;
      updateFromPointer(e.clientX, e.clientY, true);
    };

    canvas.addEventListener('pointerup', finishDrag);
    canvas.addEventListener('pointercancel', () => {
      isDragging = false;
    });

    // Keyboard steering for accessibility
    canvas.addEventListener('keydown', (e) => {
      const step = 0.05;
      let v = state.controls.target_valence ?? 0.5;
      let en = state.controls.target_energy ?? 0.5;
      if (e.key === 'ArrowRight') v = Math.min(1, v + step);
      else if (e.key === 'ArrowLeft') v = Math.max(0, v - step);
      else if (e.key === 'ArrowUp') en = Math.min(1, en + step);
      else if (e.key === 'ArrowDown') en = Math.max(0, en - step);
      else return;
      e.preventDefault();
      setMoodCoordinates(Number(v.toFixed(2)), Number(en.toFixed(2)), null, true);
    });

    // Preset chips
    document.querySelectorAll('#mood-presets .preset-chip').forEach((chip) => {
      chip.addEventListener('click', () => {
        const key = chip.dataset.preset;
        const preset = MOOD_PRESETS[key];
        if (!preset) return;
        setMoodCoordinates(preset.valence, preset.energy, key, true);
      });
    });

    drawMoodPad();
  }

  function setMoodCoordinates(valence, energy, presetKey = null, shouldFetch = false) {
    state.controls.target_valence = valence;
    state.controls.target_energy = energy;

    const badge = $('mood-coords-badge');
    if (valence === null || energy === null) {
      badge.textContent = 'Any Mood';
      presetKey = 'any';
    } else {
      badge.textContent = `V: ${valence.toFixed(2)} • E: ${energy.toFixed(2)}`;
    }

    document.querySelectorAll('#mood-presets .preset-chip').forEach((chip) => {
      chip.classList.toggle('active', presetKey ? chip.dataset.preset === presetKey : false);
    });

    drawMoodPad();
    if (shouldFetch) {
      fetchRecommendations();
    }
  }

  function drawMoodPad() {
    const canvas = $('mood-pad');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const W = 280;
    const H = 280;

    ctx.clearRect(0, 0, W, H);

    // Quadrant ambient tints
    const drawQuad = (x, y, color) => {
      const grad = ctx.createRadialGradient(x, y, 8, x, y, 165);
      grad.addColorStop(0, color);
      grad.addColorStop(1, 'rgba(13, 19, 34, 0)');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, W, H);
    };

    drawQuad(W * 0.8, H * 0.2, 'rgba(34, 211, 238, 0.17)');   // Happy / Euphoric
    drawQuad(W * 0.2, H * 0.2, 'rgba(244, 63, 94, 0.14)');    // Energetic / Intense
    drawQuad(W * 0.8, H * 0.8, 'rgba(16, 185, 129, 0.15)');   // Calm / Chill
    drawQuad(W * 0.2, H * 0.8, 'rgba(99, 102, 241, 0.16)');   // Melancholic

    // Concentric rings
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.13)';
    ctx.lineWidth = 1;
    [45, 90, 130].forEach((r) => {
      ctx.beginPath();
      ctx.arc(W / 2, H / 2, r, 0, Math.PI * 2);
      ctx.stroke();
    });

    // Crosshairs
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(W / 2, 0);
    ctx.lineTo(W / 2, H);
    ctx.moveTo(0, H / 2);
    ctx.lineTo(W, H / 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Quadrant hints
    ctx.font = '600 10px "Plus Jakarta Sans", sans-serif';
    ctx.fillStyle = 'rgba(148, 163, 184, 0.55)';
    ctx.textAlign = 'left';
    ctx.fillText('INTENSE', 12, 28);
    ctx.fillText('MELANCHOLIC', 12, H - 18);
    ctx.textAlign = 'right';
    ctx.fillText('EUPHORIC', W - 12, 28);
    ctx.fillText('CALM / CHILL', W - 12, H - 18);

    const v = state.controls.target_valence;
    const en = state.controls.target_energy;

    if (v === null || en === null) {
      ctx.textAlign = 'center';
      ctx.fillStyle = 'rgba(226, 232, 240, 0.52)';
      ctx.font = '500 11px "Plus Jakarta Sans", sans-serif';
      ctx.fillText('Click or drag to steer mood', W / 2, H / 2 + 4);
      return;
    }

    const px = v * W;
    const py = (1 - en) * H;

    // Guide lines to selected point
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.45)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, H);
    ctx.moveTo(0, py);
    ctx.lineTo(W, py);
    ctx.stroke();

    // Outer halo
    ctx.fillStyle = 'rgba(34, 211, 238, 0.25)';
    ctx.beginPath();
    ctx.arc(px, py, 14, 0, Math.PI * 2);
    ctx.fill();

    // Inner dot
    ctx.fillStyle = '#22d3ee';
    ctx.strokeStyle = '#0b0f19';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(px, py, 6.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  /* ==================== SLIDERS & STUDIO CONTROLS ==================== */
  function initStudioControls() {
    const debouncedRecommend = debounce(() => fetchRecommendations(), 180);

    const bindSlider = (sliderId, labelId, key) => {
      const slider = $(sliderId);
      const label = $(labelId);
      slider.addEventListener('input', () => {
        const val = parseFloat(slider.value);
        state.controls[key] = val;
        label.textContent = val.toFixed(2);
        debouncedRecommend();
      });
    };

    bindSlider('mood-weight-slider', 'mood-weight-value', 'mood_weight');
    bindSlider('lambda-mmr-slider', 'lambda-mmr-value', 'lambda_mmr');
    bindSlider('calibration-weight-slider', 'calibration-weight-value', 'calibration_weight');
    bindSlider('popularity-penalty-slider', 'popularity-penalty-value', 'popularity_penalty');

    $('enable-mmr-toggle').addEventListener('change', (e) => {
      state.controls.enable_mmr = e.target.checked;
      $('lambda-mmr-slider').disabled = !e.target.checked;
      fetchRecommendations();
    });

    $('enable-calibration-toggle').addEventListener('change', (e) => {
      state.controls.enable_calibration = e.target.checked;
      $('calibration-weight-slider').disabled = !e.target.checked;
      fetchRecommendations();
    });

    $('apply-prefs-btn').addEventListener('click', applyPreferences);
    $('refresh-recs-btn').addEventListener('click', fetchRecommendations);

    $('user-select').addEventListener('change', (e) => {
      if (e.target.value) {
        onUserChanged(e.target.value);
      }
    });

    // Calibration dimension switcher
    document.querySelectorAll('#calibration-dim-switch .seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.calibrationDim = btn.dataset.dim;
        document.querySelectorAll('#calibration-dim-switch .seg-btn').forEach((b) => {
          b.classList.toggle('active', b === btn);
        });
        renderCalibrationChart(state.lastTasteDistribution);
      });
    });
  }

  function setAnchorSong(song) {
    state.controls.seed_song_id = getSongId(song);
    state.controls.seed_song_meta = song;
    renderAnchorBox();
    fetchRecommendations();
    showToast(`Anchored recommendations to "${song.title}"`, 'info');
  }

  function clearAnchorSong(shouldFetch = true) {
    state.controls.seed_song_id = null;
    state.controls.seed_song_meta = null;
    renderAnchorBox();
    if (shouldFetch) fetchRecommendations();
  }

  function renderAnchorBox() {
    const box = $('anchor-song-box');
    box.innerHTML = '';
    const song = state.controls.seed_song_meta;
    if (!song) {
      box.className = 'anchor-box empty';
      box.appendChild(el('span', 'anchor-placeholder', 'None selected — click "More Like This" on any track'));
      return;
    }
    box.className = 'anchor-box active';
    const meta = el('div', 'anchor-song-meta');
    meta.appendChild(el('div', 'anchor-song-title', song.title || 'Selected Track'));
    meta.appendChild(el('div', 'anchor-song-artist', song.artist || ''));
    const clearBtn = el('button', 'icon-btn', '×');
    clearBtn.type = 'button';
    clearBtn.title = 'Clear anchor track';
    clearBtn.setAttribute('aria-label', 'Clear anchor track');
    clearBtn.addEventListener('click', () => clearAnchorSong(true));

    box.appendChild(meta);
    box.appendChild(clearBtn);
  }

  /* ==================== RECOMMENDATIONS ENGINE CALL ==================== */
  async function fetchRecommendations() {
    if (!state.activeUserId) return;
    const loader = $('feed-loading-indicator');
    loader.classList.remove('hidden');

    try {
      const payload = {
        user_id: state.activeUserId,
        top_k: state.controls.top_k,
        lambda_mmr: state.controls.lambda_mmr,
        calibration_weight: state.controls.calibration_weight,
        popularity_penalty: state.controls.popularity_penalty,
        target_valence: state.controls.target_valence,
        target_energy: state.controls.target_energy,
        mood_weight: state.controls.mood_weight,
        seed_song_id: state.controls.seed_song_id,
        enable_calibration: state.controls.enable_calibration,
        enable_mmr: state.controls.enable_mmr,
      };

      const res = await apiRequest('/api/recommend', {
        method: 'POST',
        body: JSON.stringify(payload),
      });

      state.recommendations = Array.isArray(res.recommendations) ? res.recommendations : [];
      state.lastMetrics = res.metrics || {};
      state.lastTasteDistribution = res.taste_distribution || null;

      renderMetricsStrip(state.lastMetrics);
      renderCalibrationChart(state.lastTasteDistribution);
      renderRecommendations(state.recommendations);
      updateFeedSubtitle();
    } catch (err) {
      showToast(`Recommendation error: ${err.message}`, 'error');
    } finally {
      loader.classList.add('hidden');
    }
  }

  function updateFeedSubtitle() {
    const parts = [];
    if (state.controls.target_valence !== null && state.controls.target_energy !== null) {
      parts.push(`Mood (${state.controls.target_valence.toFixed(2)}, ${state.controls.target_energy.toFixed(2)})`);
    } else {
      parts.push('Any Mood');
    }
    parts.push(state.controls.enable_mmr ? `λ_MMR=${state.controls.lambda_mmr.toFixed(2)}` : 'MMR Off');
    parts.push(state.controls.enable_calibration ? 'KL-Calibrated' : 'Calibration Off');
    if (state.controls.seed_song_meta) {
      parts.push(`Anchor: ${state.controls.seed_song_meta.title}`);
    }
    $('feed-context-subtitle').textContent = parts.join(' • ');
  }

  function renderMetricsStrip(metrics) {
    const m = metrics || {};
    const ild = m.ild ?? m.intra_list_diversity ?? m.diversity;
    const longTail = m.long_tail_share ?? m.long_tail_pct ?? m.long_tail_ratio;
    const kl = m.kl_calibration_error ?? m.kl_divergence ?? m.kl_error ?? m.kl;
    const alpha = m.collab_weight ?? m.hybrid_alpha ?? m.alpha;

    $('metric-ild').textContent = formatNum(ild, 3);
    $('metric-longtail').textContent = formatPct(longTail);
    $('metric-kl').textContent = formatNum(kl, 4);
    $('metric-alpha').textContent = formatNum(alpha, 2);
  }

  /* ==================== TASTE CALIBRATION CHART ==================== */
  function normalizeDistributionPayload(dist, dim) {
    if (!dist || typeof dist !== 'object') return null;

    let targetObj = null;
    let recObj = null;

    if (dist[dim] && (dist[dim].target || dist[dim].recommended)) {
      targetObj = dist[dim].target || {};
      recObj = dist[dim].recommended || {};
    } else if (dim === 'genres' && (dist.genre || dist.target_genres)) {
      targetObj = (dist.genre && dist.genre.target) || dist.target_genres || {};
      recObj = (dist.genre && dist.genre.recommended) || dist.recommended_genres || {};
    } else if (dim === 'languages' && (dist.language || dist.target_languages)) {
      targetObj = (dist.language && dist.language.target) || dist.target_languages || {};
      recObj = (dist.language && dist.language.recommended) || dist.recommended_languages || {};
    } else if (dist.target || dist.recommended) {
      targetObj = dist.target || {};
      recObj = dist.recommended || {};
    }

    if (!targetObj && !recObj) return null;

    const labelSet = new Set([...Object.keys(targetObj || {}), ...Object.keys(recObj || {})]);
    const labels = Array.from(labelSet);
    if (labels.length === 0) return null;

    // Sort by combined weight descending, keep top 10 for crisp readability
    labels.sort((a, b) => {
      const sumA = Number(targetObj[a] || 0) + Number(recObj[a] || 0);
      const sumB = Number(targetObj[b] || 0) + Number(recObj[b] || 0);
      return sumB - sumA;
    });
    const topLabels = labels.slice(0, 10);

    const rawValues = [
      ...topLabels.map((k) => Number(targetObj[k] || 0)),
      ...topLabels.map((k) => Number(recObj[k] || 0)),
    ];
    const maxVal = Math.max(...rawValues, 0);
    const scale = maxVal <= 1.0001 ? 100 : 1;

    return {
      labels: topLabels,
      target: topLabels.map((k) => Number((Number(targetObj[k] || 0) * scale).toFixed(1))),
      recommended: topLabels.map((k) => Number((Number(recObj[k] || 0) * scale).toFixed(1))),
    };
  }

  function renderCalibrationChart(dist) {
    const emptyNote = $('calibration-empty-note');
    const canvas = $('calibration-chart');
    if (!canvas || typeof Chart === 'undefined') return;

    const normalized = normalizeDistributionPayload(dist, state.calibrationDim);
    if (!normalized) {
      emptyNote.classList.remove('hidden');
      if (state.charts.calibration) {
        state.charts.calibration.destroy();
        state.charts.calibration = null;
      }
      return;
    }

    emptyNote.classList.add('hidden');

    if (state.charts.calibration) {
      state.charts.calibration.destroy();
    }

    state.charts.calibration = new Chart(canvas.getContext('2d'), {
      type: 'bar',
      data: {
        labels: normalized.labels,
        datasets: [
          {
            label: 'Your Target Taste %',
            data: normalized.target,
            backgroundColor: 'rgba(99, 102, 241, 0.78)',
            borderColor: '#818cf8',
            borderWidth: 1,
            borderRadius: 6,
          },
          {
            label: 'Recommended Playlist %',
            data: normalized.recommended,
            backgroundColor: 'rgba(34, 211, 238, 0.78)',
            borderColor: '#22d3ee',
            borderWidth: 1,
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            labels: { color: '#cbd5e1', font: { family: 'Plus Jakarta Sans', size: 12 } },
          },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.dataset.label}: ${ctx.parsed.y}%`,
            },
          },
        },
        scales: {
          x: {
            ticks: { color: '#94a3b8', font: { size: 11 } },
            grid: { color: 'rgba(148, 163, 184, 0.08)' },
          },
          y: {
            beginAtZero: true,
            suggestedMax: 60,
            ticks: {
              color: '#94a3b8',
              callback: (v) => `${v}%`,
            },
            grid: { color: 'rgba(148, 163, 184, 0.08)' },
          },
        },
      },
    });
  }

  /* ==================== RECOMMENDATION TRACK CARDS ==================== */
  function extractAttributions(song) {
    const raw =
      song.feature_contributions ||
      song.attributions ||
      song.attribution ||
      song.score_breakdown ||
      song.contributions ||
      null;

    if (!raw || typeof raw !== 'object') return null;

    const pick = (...keys) => {
      for (const k of keys) {
        if (raw[k] !== undefined && raw[k] !== null && !Number.isNaN(Number(raw[k]))) {
          return Number(raw[k]);
        }
      }
      return 0;
    };

    const items = [
      { label: 'Mood', val: pick('mood', 'mood_match', 'mood_score') },
      { label: 'Audio', val: pick('audio', 'acoustic', 'audio_sim', 'content_audio') },
      { label: 'Genre/Lang', val: pick('genre_lang', 'metadata', 'preference', 'content_meta', 'tfidf', 'text') },
      { label: 'Collab', val: pick('collab', 'collaborative', 'cf') },
      { label: 'Long-Tail', val: pick('long_tail', 'debias', 'popularity_debias', 'novelty') },
      { label: 'Diversity', val: pick('diversity', 'mmr', 'mmr_bonus') },
    ];

    const maxVal = Math.max(...items.map((i) => Math.abs(i.val)), 0.001);
    return items.map((i) => ({
      ...i,
      pct: Math.round((Math.max(0, i.val) / maxVal) * 100),
      display: i.val.toFixed(2),
    }));
  }

  function renderRecommendations(songs) {
    const container = $('recommendations-list');
    container.innerHTML = '';

    if (!songs || songs.length === 0) {
      container.appendChild(
        el('div', 'empty-state', 'No matching tracks found with current filters. Try adjusting preferences, mood, or muted artists.')
      );
      return;
    }

    songs.forEach((song, idx) => {
      container.appendChild(buildTrackCard(song, idx + 1));
    });
  }

  function buildTrackCard(song, rank) {
    const songId = String(getSongId(song));
    const card = el('article', 'track-card');
    card.dataset.songId = songId;
    if (state.player.song && String(getSongId(state.player.song)) === songId && state.player.isPlaying) {
      card.classList.add('is-playing');
    }

    // Top row: Rank, Title/Artist/Year, Badges
    const topRow = el('div', 'track-top-row');
    const identity = el('div', 'track-identity');
    identity.appendChild(el('div', 'rank-badge', `#${rank}`));

    const headings = el('div', 'track-headings');
    headings.appendChild(el('h3', 'track-title', song.title || 'Untitled Track'));
    const yearStr = song.year ? ` • ${song.year}` : '';
    const subgenreStr = song.subgenre && song.subgenre !== song.genre ? ` (${song.subgenre})` : '';
    headings.appendChild(el('p', 'track-artist-line', `${song.artist || 'Unknown Artist'}${yearStr}${subgenreStr}`));
    identity.appendChild(headings);

    const badges = el('div', 'track-badges');
    if (song.language) badges.appendChild(el('span', 'badge badge-indigo', song.language));
    if (song.genre) badges.appendChild(el('span', 'badge badge-cyan', song.genre));
    if (song.popularity !== undefined && song.popularity !== null) {
      badges.appendChild(el('span', 'badge badge-neutral mono', `Pop ${Math.round(Number(song.popularity))}`));
    }
    if (song.is_long_tail) {
      badges.appendChild(el('span', 'badge badge-emerald', 'Long-Tail Indie'));
    }

    topRow.appendChild(identity);
    topRow.appendChild(badges);
    card.appendChild(topRow);

    // Audio Mini Bars
    const audioGrid = el('div', 'audio-bars-grid');
    const valence = clamp01(song.valence);
    const energy = clamp01(song.energy);
    const dance = clamp01(song.danceability);
    const tempo = Number(song.tempo || 110);
    const tempoPct = Math.max(8, Math.min(100, ((tempo - 50) / 150) * 100));

    audioGrid.appendChild(buildAudioStat('Valence', `${Math.round(valence * 100)}%`, valence * 100, 'valence'));
    audioGrid.appendChild(buildAudioStat('Energy', `${Math.round(energy * 100)}%`, energy * 100, 'energy'));
    audioGrid.appendChild(buildAudioStat('Danceability', `${Math.round(dance * 100)}%`, dance * 100, 'dance'));
    audioGrid.appendChild(buildAudioStat('Tempo', `${Math.round(tempo)} BPM`, tempoPct, 'tempo'));
    card.appendChild(audioGrid);

    // Explainability Pills + Feature Attribution Breakdown
    const explainWrap = el('div', 'explain-section');
    const explainHeader = el('div', 'explain-header');
    explainHeader.appendChild(el('span', 'explain-label', 'Why this song?'));

    const attrs = extractAttributions(song);
    let attrPanel = null;
    if (attrs) {
      const toggleAttrBtn = el('button', 'btn btn-ghost btn-xs', rank === 1 ? 'Hide Attribution' : 'Feature Attribution');
      toggleAttrBtn.type = 'button';
      attrPanel = buildAttributionPanel(attrs);
      if (rank !== 1) attrPanel.classList.add('hidden');

      toggleAttrBtn.addEventListener('click', () => {
        const isHidden = attrPanel.classList.toggle('hidden');
        toggleAttrBtn.textContent = isHidden ? 'Feature Attribution' : 'Hide Attribution';
      });
      explainHeader.appendChild(toggleAttrBtn);
    }
    explainWrap.appendChild(explainHeader);

    const pillsWrap = el('div', 'explain-pills');
    const explanations = Array.isArray(song.explanations) ? song.explanations : [];
    if (explanations.length > 0) {
      explanations.forEach((exp) => {
        const text = typeof exp === 'string' ? exp : exp.reason || exp.label || exp.text || JSON.stringify(exp);
        pillsWrap.appendChild(el('span', 'explain-pill', text));
      });
    } else {
      pillsWrap.appendChild(el('span', 'explain-pill', 'Balanced acoustic & preference match'));
    }
    explainWrap.appendChild(pillsWrap);
    if (attrPanel) explainWrap.appendChild(attrPanel);
    card.appendChild(explainWrap);

    // Action Buttons Row
    const actionsRow = el('div', 'track-actions-row');
    const btnGroup = el('div', 'track-action-buttons');

    const playBtn = el('button', 'btn btn-primary btn-xs', '▶ Play');
    playBtn.type = 'button';
    playBtn.addEventListener('click', () => playSong(song));

    const isLiked = state.likedIds.has(songId);
    const likeBtn = el('button', `btn btn-ghost btn-xs ${isLiked ? 'btn-liked' : ''}`, isLiked ? '♥ Liked' : '♡ Like');
    likeBtn.type = 'button';
    likeBtn.addEventListener('click', () => handleInteraction(song, isLiked ? 'unlike' : 'like'));

    const isDisliked = state.dislikedIds.has(songId);
    const dislikeBtn = el('button', `btn btn-ghost btn-xs ${isDisliked ? 'btn-disliked' : ''}`, isDisliked ? '✕ Disliked' : '✕ Dislike');
    dislikeBtn.type = 'button';
    dislikeBtn.addEventListener('click', () => handleInteraction(song, isDisliked ? 'undislike' : 'dislike'));

    const anchorBtn = el('button', 'btn btn-indigo btn-xs', '✦ More Like This');
    anchorBtn.type = 'button';
    anchorBtn.addEventListener('click', () => setAnchorSong(song));

    const muteBtn = el('button', 'btn btn-ghost btn-xs', 'Mute Artist');
    muteBtn.type = 'button';
    muteBtn.addEventListener('click', () => handleInteraction(song, 'mute_artist'));

    btnGroup.append(playBtn, likeBtn, dislikeBtn, anchorBtn, muteBtn);
    actionsRow.appendChild(btnGroup);

    if (song.score !== undefined || song.final_score !== undefined) {
      const scoreVal = Number(song.final_score ?? song.score);
      actionsRow.appendChild(el('span', 'mono muted-text', `Score ${scoreVal.toFixed(3)}`));
    }

    card.appendChild(actionsRow);
    return card;
  }

  function buildAudioStat(label, displayVal, widthPct, typeClass) {
    const wrap = el('div', 'audio-stat');
    const head = el('div', 'audio-stat-head');
    head.appendChild(el('span', '', label));
    head.appendChild(el('span', 'mono', displayVal));
    const bar = el('div', 'audio-stat-bar');
    const fill = el('div', `audio-stat-fill ${typeClass}`);
    fill.style.width = `${Math.max(4, Math.min(100, widthPct))}%`;
    bar.appendChild(fill);
    wrap.append(head, bar);
    return wrap;
  }

  function buildAttributionPanel(attrs) {
    const panel = el('div', 'attribution-panel');
    const grid = el('div', 'attribution-grid');
    attrs.forEach((item) => {
      const cell = el('div', 'attr-item');
      const row = el('div', 'attr-row');
      row.appendChild(el('span', '', item.label));
      row.appendChild(el('span', 'mono', item.display));
      const track = el('div', 'attr-track');
      const fill = el('div', 'attr-fill');
      fill.style.width = `${item.pct}%`;
      track.appendChild(fill);
      cell.append(row, track);
      grid.appendChild(cell);
    });
    panel.appendChild(grid);
    return panel;
  }

  /* ==================== INTERACTIONS & FEEDBACK ==================== */
  async function handleInteraction(song, action) {
    if (!state.activeUserId) return;
    const songId = getSongId(song);
    try {
      await apiRequest('/api/interact', {
        method: 'POST',
        body: JSON.stringify({
          user_id: state.activeUserId,
          song_id: songId,
          artist: song.artist || '',
          action,
        }),
      });

      const messages = {
        like: `Liked "${song.title}"`,
        unlike: `Removed like on "${song.title}"`,
        dislike: `Disliked "${song.title}" — tuning future recommendations`,
        undislike: `Removed dislike on "${song.title}"`,
        mute_artist: `Muted artist "${song.artist}"`,
        unmute_artist: `Unmuted artist "${song.artist}"`,
        play: `Playing "${song.title}"`,
      };
      if (action !== 'play') {
        showToast(messages[action] || `Recorded ${action}`, 'success');
      }

      await loadProfile(state.activeUserId);
      if (action !== 'play') {
        await fetchRecommendations();
      }
    } catch (err) {
      showToast(`Action failed: ${err.message}`, 'error');
    }
  }

  /* ==================== LIVE CATALOG SEARCH ==================== */
  function initSearch() {
    const input = $('song-search-input');
    const langFilter = $('search-lang-filter');
    const genreFilter = $('search-genre-filter');
    const clearBtn = $('clear-search-btn');

    const runSearch = async () => {
      const q = input.value.trim();
      const language = langFilter.value;
      const genre = genreFilter.value;

      if (!q && !language && !genre) {
        $('search-results-panel').classList.add('hidden');
        clearBtn.classList.add('hidden');
        return;
      }

      clearBtn.classList.remove('hidden');
      try {
        const params = new URLSearchParams({ q, language, genre, limit: '18' });
        const res = await apiRequest(`/api/songs?${params.toString()}`);
        const songs = Array.isArray(res.songs) ? res.songs : [];
        renderSearchResults(songs);
      } catch (err) {
        showToast(`Search failed: ${err.message}`, 'error');
      }
    };

    const debouncedSearch = debounce(runSearch, 260);
    input.addEventListener('input', debouncedSearch);
    langFilter.addEventListener('change', runSearch);
    genreFilter.addEventListener('change', runSearch);

    clearBtn.addEventListener('click', () => {
      input.value = '';
      langFilter.value = '';
      genreFilter.value = '';
      $('search-results-panel').classList.add('hidden');
      clearBtn.classList.add('hidden');
    });
  }

  function renderSearchResults(songs) {
    const panel = $('search-results-panel');
    const list = $('search-results-list');
    const count = $('search-results-count');
    panel.classList.remove('hidden');
    list.innerHTML = '';
    count.textContent = `${songs.length} matches`;

    if (songs.length === 0) {
      list.appendChild(el('div', 'empty-state', 'No songs matched that search query.'));
      return;
    }

    songs.forEach((song) => {
      const card = el('div', 'search-item');
      const info = el('div');
      info.appendChild(el('div', 'search-item-title', song.title || 'Untitled'));
      info.appendChild(
        el('div', 'search-item-sub', `${song.artist || ''} • ${song.language || ''} • ${song.genre || ''}`)
      );

      const actions = el('div', 'search-item-actions');
      const playBtn = el('button', 'btn btn-primary btn-xs', '▶ Play');
      playBtn.type = 'button';
      playBtn.addEventListener('click', () => playSong(song));

      const likeBtn = el('button', 'btn btn-ghost btn-xs', '♡ Like');
      likeBtn.type = 'button';
      likeBtn.addEventListener('click', () => handleInteraction(song, 'like'));

      const anchorBtn = el('button', 'btn btn-indigo btn-xs', '✦ Anchor');
      anchorBtn.type = 'button';
      anchorBtn.addEventListener('click', () => setAnchorSong(song));

      actions.append(playBtn, likeBtn, anchorBtn);
      card.append(info, actions);
      list.appendChild(card);
    });
  }

  /* ==================== MINI PLAYER & WEB AUDIO SYNTH ==================== */
  function initMiniPlayer() {
    $('mini-play-pause-btn').addEventListener('click', () => {
      if (!state.player.song) return;
      if (state.player.isPlaying) {
        pausePlayback();
      } else {
        resumePlayback();
      }
    });

    $('mini-audio-toggle-btn').addEventListener('click', () => {
      state.player.synthEnabled = !state.player.synthEnabled;
      $('mini-audio-toggle-btn').textContent = `Synth: ${state.player.synthEnabled ? 'On' : 'Off'}`;
      if (!state.player.synthEnabled) {
        stopSynth();
      } else if (state.player.isPlaying && state.player.song) {
        startSynthForSong(state.player.song);
      }
    });

    $('mini-like-btn').addEventListener('click', () => {
      if (state.player.song) handleInteraction(state.player.song, 'like');
    });

    $('mini-anchor-btn').addEventListener('click', () => {
      if (state.player.song) setAnchorSong(state.player.song);
    });

    $('mini-close-btn').addEventListener('click', () => {
      pausePlayback();
      state.player.song = null;
      $('mini-player').classList.add('hidden');
      highlightPlayingCard();
    });
  }

  function playSong(song) {
    state.player.song = song;
    state.player.progress = 0;
    state.player.isPlaying = true;

    $('mini-title').textContent = song.title || 'Untitled';
    $('mini-artist').textContent = `${song.artist || 'Unknown'} • ${song.genre || ''} (${song.language || ''})`;
    $('mini-player').classList.remove('hidden');

    resumePlayback();
    highlightPlayingCard();
    handleInteraction(song, 'play');
  }

  function resumePlayback() {
    if (!state.player.song) return;
    state.player.isPlaying = true;
    $('mini-play-pause-btn').textContent = 'Pause';
    $('mini-eq-bars').classList.add('animating');

    clearInterval(state.player.timerId);
    state.player.timerId = setInterval(() => {
      state.player.progress += 0.25;
      if (state.player.progress >= state.player.duration) {
        state.player.progress = 0;
      }
      updatePlayerProgressUI();
    }, 250);

    if (state.player.synthEnabled) {
      startSynthForSong(state.player.song);
    }
    highlightPlayingCard();
  }

  function pausePlayback() {
    state.player.isPlaying = false;
    $('mini-play-pause-btn').textContent = 'Play';
    $('mini-eq-bars').classList.remove('animating');
    clearInterval(state.player.timerId);
    stopSynth();
    highlightPlayingCard();
  }

  function updatePlayerProgressUI() {
    const pct = Math.min(100, (state.player.progress / state.player.duration) * 100);
    const secs = Math.floor(state.player.progress);
    $('mini-elapsed').textContent = `0:${String(secs).padStart(2, '0')}`;
    $('mini-progress-fill').style.width = `${pct}%`;
    $('mini-progress-bar').setAttribute('aria-valuenow', String(Math.round(pct)));
  }

  function highlightPlayingCard() {
    const playingId = state.player.song && state.player.isPlaying ? String(getSongId(state.player.song)) : null;
    document.querySelectorAll('.track-card').forEach((card) => {
      card.classList.toggle('is-playing', playingId !== null && card.dataset.songId === playingId);
    });
  }

  function startSynthForSong(song) {
    stopSynth();
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;

    try {
      if (!state.player.audioCtx) {
        state.player.audioCtx = new AudioCtx();
      }
      const ctx = state.player.audioCtx;
      if (ctx.state === 'suspended') {
        ctx.resume();
      }

      const valence = clamp01(song.valence ?? 0.5);
      const energy = clamp01(song.energy ?? 0.5);
      const tempo = Number(song.tempo || 110);

      // Gentle ambient chord arpeggio mapped to track mood
      const baseHz = valence > 0.5 ? 261.63 : 220.0; // C4 vs A3
      const intervals = valence > 0.5 ? [1, 1.25, 1.5, 1.875] : [1, 1.189, 1.5, 1.782];
      let step = 0;

      const triggerNote = () => {
        if (!state.player.isPlaying || !state.player.synthEnabled) return;
        const now = ctx.currentTime;
        const osc = ctx.createOscillator();
        const filter = ctx.createBiquadFilter();
        const gain = ctx.createGain();

        osc.type = energy > 0.65 ? 'triangle' : 'sine';
        osc.frequency.setValueAtTime(baseHz * intervals[step % intervals.length], now);
        step += 1;

        filter.type = 'lowpass';
        filter.frequency.setValueAtTime(600 + energy * 1400, now);

        gain.gain.setValueAtTime(0.0001, now);
        gain.gain.exponentialRampToValueAtTime(0.045, now + 0.08);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.85);

        osc.connect(filter);
        filter.connect(gain);
        gain.connect(ctx.destination);

        osc.start(now);
        osc.stop(now + 0.9);
      };

      triggerNote();
      const beatMs = Math.max(320, Math.min(900, Math.round(60000 / Math.max(60, tempo))));
      state.player.synthTimerId = setInterval(triggerNote, beatMs);
    } catch (_) {
      // Ignore audio restrictions silently
    }
  }

  function stopSynth() {
    clearInterval(state.player.synthTimerId);
    state.player.synthTimerId = null;
  }

  /* ==================== EVALUATION BENCHMARKS VIEW ==================== */
  function initBenchmarksView() {
    $('reload-benchmarks-btn').addEventListener('click', loadBenchmarks);
    const img = $('bench-report-img');
    const fallback = $('bench-figure-fallback');
    if (img) {
      img.addEventListener('load', () => {
        img.classList.remove('hidden');
        fallback.classList.add('hidden');
      });
      img.addEventListener('error', () => {
        img.classList.add('hidden');
        fallback.classList.remove('hidden');
      });
    }
  }

  async function loadBenchmarks() {
    try {
      const data = await apiRequest('/api/benchmarks');
      state.benchmarks = data;
      renderBenchmarks(data);
    } catch (err) {
      showToast(`Failed to load benchmarks: ${err.message}`, 'error');
    }
  }

  function normalizeBenchmarkModels(data) {
    const rawModels = Array.isArray(data.models) ? data.models : [];
    return rawModels.map((m) => ({
      name: m.model || m.model_name || m.name || 'Model',
      precision: Number(m.precision_at_10 ?? m['Precision@10'] ?? m.precision ?? 0),
      ndcg: Number(m.ndcg_at_10 ?? m['NDCG@10'] ?? m.ndcg ?? 0),
      ild: Number(m.ild ?? m.intra_list_diversity ?? m['ILD'] ?? 0),
      longTail: Number(m.long_tail_share ?? m.long_tail_coverage ?? m.long_tail ?? 0),
      kl: Number(m.kl_calibration_error ?? m.kl_error ?? m.kl_divergence ?? m.kl ?? 0),
    }));
  }

  function renderBenchmarks(data) {
    const pillsWrap = $('bench-summary-pills');
    pillsWrap.innerHTML = '';
    if (data.num_eval_users !== undefined) {
      pillsWrap.appendChild(el('span', 'badge badge-indigo mono', `${data.num_eval_users} Eval Users`));
    }
    if (data.catalog_size !== undefined) {
      pillsWrap.appendChild(el('span', 'badge badge-cyan mono', `${Number(data.catalog_size).toLocaleString()} Catalog Songs`));
    }

    const models = normalizeBenchmarkModels(data);
    const wrap = $('benchmarks-table-wrap');
    wrap.innerHTML = '';

    if (models.length === 0) {
      wrap.appendChild(el('div', 'empty-state', 'No benchmark rows returned by /api/benchmarks.'));
      return;
    }

    const table = el('table', 'bench-table');
    const thead = document.createElement('thead');
    const headRow = document.createElement('tr');
    ['Model', 'Precision@10', 'NDCG@10', 'Intra-List Diversity', 'Long-Tail Share', 'KL Calibration Error'].forEach(
      (h) => headRow.appendChild(el('th', '', h))
    );
    thead.appendChild(headRow);
    table.appendChild(thead);

    const tbody = document.createElement('tbody');
    models.forEach((m) => {
      const tr = document.createElement('tr');
      if (m.name.toLowerCase().includes('calibrated')) {
        tr.classList.add('highlight-row');
      }
      tr.appendChild(el('td', '', m.name));
      tr.appendChild(el('td', 'mono', m.precision.toFixed(4)));
      tr.appendChild(el('td', 'mono', m.ndcg.toFixed(4)));
      tr.appendChild(el('td', 'mono', m.ild.toFixed(4)));
      tr.appendChild(el('td', 'mono', formatPct(m.longTail)));
      tr.appendChild(el('td', 'mono', m.kl.toFixed(4)));
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    wrap.appendChild(table);

    renderBenchmarkCharts(models);
  }

  function renderBenchmarkCharts(models) {
    if (typeof Chart === 'undefined') return;
    const labels = models.map((m) => m.name);

    const metricsCanvas = $('bench-metrics-chart');
    if (state.charts.benchMetrics) state.charts.benchMetrics.destroy();
    state.charts.benchMetrics = new Chart(metricsCanvas.getContext('2d'), {
      type: 'bar',
      data: {
        labels,
        datasets: [
          {
            label: 'Precision@10',
            data: models.map((m) => m.precision),
            backgroundColor: 'rgba(99, 102, 241, 0.8)',
            borderRadius: 5,
          },
          {
            label: 'NDCG@10',
            data: models.map((m) => m.ndcg),
            backgroundColor: 'rgba(168, 85, 247, 0.8)',
            borderRadius: 5,
          },
          {
            label: 'ILD Diversity',
            data: models.map((m) => m.ild),
            backgroundColor: 'rgba(34, 211, 238, 0.8)',
            borderRadius: 5,
          },
          {
            label: 'Long-Tail Share',
            data: models.map((m) => (m.longTail > 1.01 ? m.longTail / 100 : m.longTail)),
            backgroundColor: 'rgba(16, 185, 129, 0.8)',
            borderRadius: 5,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: '#cbd5e1' } },
        },
        scales: {
          x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.08)' } },
          y: { beginAtZero: true, max: 1.0, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.08)' } },
        },
      },
    });

    const klCanvas = $('bench-kl-chart');
    if (state.charts.benchKl) state.charts.benchKl.destroy();
    state.charts.benchKl = new Chart(klCanvas.getContext('2d'), {
      type: 'bar',
      data: {
        labels,
        datasets: [
          {
            label: 'KL Calibration Error (Lower is Better)',
            data: models.map((m) => m.kl),
            backgroundColor: models.map((m) =>
              m.name.toLowerCase().includes('calibrated')
                ? 'rgba(16, 185, 129, 0.85)'
                : 'rgba(244, 63, 94, 0.72)'
            ),
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: '#cbd5e1' } },
        },
        scales: {
          x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.08)' } },
          y: { beginAtZero: true, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.08)' } },
        },
      },
    });
  }

  /* ==================== LISTENING HISTORY & PROFILE VIEW ==================== */
  function initProfileView() {
    $('reset-profile-btn').addEventListener('click', async () => {
      if (!state.activeUserId) return;
      if (!window.confirm('Reset all likes, dislikes, muted artists, and listening history for this user?')) {
        return;
      }
      try {
        await apiRequest('/api/profile/reset', {
          method: 'POST',
          body: JSON.stringify({ user_id: state.activeUserId }),
        });
        showToast('Listener profile reset', 'info');
        await loadProfile(state.activeUserId);
        await fetchRecommendations();
      } catch (err) {
        showToast(`Profile reset failed: ${err.message}`, 'error');
      }
    });
  }

  function renderProfileView(profile) {
    const user = profile.user || {};
    const liked = Array.isArray(profile.liked_songs) ? profile.liked_songs : [];
    const disliked = Array.isArray(profile.disliked_songs) ? profile.disliked_songs : [];
    const muted = Array.isArray(profile.muted_artists) ? profile.muted_artists : [];
    const history = Array.isArray(profile.history) ? profile.history : [];

    $('profile-display-name').textContent = user.display_name || `User #${getUserId(user)}`;
    const chips = $('profile-meta-chips');
    chips.innerHTML = '';
    (user.preferred_languages || []).forEach((l) => chips.appendChild(el('span', 'badge badge-indigo', l)));
    (user.preferred_genres || []).forEach((g) => chips.appendChild(el('span', 'badge badge-cyan', g)));
    (user.preferred_artists || []).forEach((a) => chips.appendChild(el('span', 'badge badge-emerald', `★ ${a}`)));

    $('liked-count').textContent = String(liked.length);
    $('disliked-count').textContent = String(disliked.length);
    $('muted-count').textContent = String(muted.length);
    $('history-count').textContent = `${history.length} events`;

    renderProfileSongList($('profile-liked-list'), liked, 'No liked tracks yet.', 'unlike');
    renderProfileSongList($('profile-disliked-list'), disliked, 'No disliked tracks.', 'undislike');
    renderMutedList($('profile-muted-list'), muted);
    renderHistoryTimeline($('profile-history-list'), history);
  }

  function renderProfileSongList(container, songs, emptyMsg, removeAction) {
    container.innerHTML = '';
    if (songs.length === 0) {
      container.appendChild(el('div', 'empty-state', emptyMsg));
      return;
    }
    songs.forEach((song) => {
      const row = el('div', 'profile-item');
      const info = el('div', 'profile-item-info');
      info.appendChild(el('div', 'profile-item-title', song.title || 'Untitled'));
      info.appendChild(el('div', 'profile-item-sub', `${song.artist || ''} • ${song.genre || ''}`));

      const btns = el('div', 'track-action-buttons');
      const playBtn = el('button', 'btn btn-ghost btn-xs', '▶');
      playBtn.type = 'button';
      playBtn.title = 'Play';
      playBtn.addEventListener('click', () => playSong(song));

      const rmBtn = el('button', 'btn btn-ghost btn-xs', 'Remove');
      rmBtn.type = 'button';
      rmBtn.addEventListener('click', () => handleInteraction(song, removeAction));

      btns.append(playBtn, rmBtn);
      row.append(info, btns);
      container.appendChild(row);
    });
  }

  function renderMutedList(container, muted) {
    container.innerHTML = '';
    if (muted.length === 0) {
      container.appendChild(el('div', 'empty-state', 'No muted artists.'));
      return;
    }
    muted.forEach((entry) => {
      const artist = typeof entry === 'string' ? entry : entry.artist || '';
      const row = el('div', 'profile-item');
      const info = el('div', 'profile-item-info');
      info.appendChild(el('div', 'profile-item-title', artist));
      info.appendChild(el('div', 'profile-item-sub', 'Filtered from feed'));

      const unmuteBtn = el('button', 'btn btn-indigo btn-xs', 'Unmute');
      unmuteBtn.type = 'button';
      unmuteBtn.addEventListener('click', () =>
        handleInteraction({ song_id: null, artist, title: artist }, 'unmute_artist')
      );

      row.append(info, unmuteBtn);
      container.appendChild(row);
    });
  }

  function renderHistoryTimeline(container, history) {
    container.innerHTML = '';
    if (history.length === 0) {
      container.appendChild(el('div', 'empty-state', 'No listening interactions recorded yet.'));
      return;
    }

    history.forEach((item) => {
      const song = item.song || item;
      const action = String(item.action || item.interaction_type || 'play').toLowerCase();
      const row = el('div', 'history-row');
      const left = el('div', 'history-left');

      const badgeClass =
        action.includes('like') && !action.includes('dis')
          ? 'badge-emerald'
          : action.includes('dislike')
          ? 'badge-rose'
          : action.includes('mute')
          ? 'badge-amber'
          : 'badge-cyan';

      left.appendChild(el('span', `badge ${badgeClass}`, action.replace('_', ' ')));

      const label = song.title
        ? `${song.title} — ${song.artist || ''}`
        : item.artist
        ? `Artist: ${item.artist}`
        : `Track #${item.song_id || ''}`;
      left.appendChild(el('span', 'profile-item-title', label));

      const ts = item.created_at || item.timestamp || '';
      row.append(left, el('span', 'mono history-time', ts));
      container.appendChild(row);
    });
  }

  /* ==================== NEW PROFILE MODAL ==================== */
  function initNewUserModal() {
    const modal = $('new-user-modal');
    const form = $('new-user-form');
    const modalLangs = new Set();
    const modalGenres = new Set();

    const openModal = () => {
      modalLangs.clear();
      modalGenres.clear();
      $('new-user-name').value = '';
      $('new-user-artists').value = '';
      renderChipCloud($('modal-languages'), state.meta.catalog.languages || [], modalLangs);
      renderChipCloud($('modal-genres'), state.meta.catalog.genres || [], modalGenres);
      modal.classList.remove('hidden');
      $('new-user-name').focus();
    };

    const closeModal = () => {
      modal.classList.add('hidden');
    };

    $('open-new-user-btn').addEventListener('click', openModal);
    $('close-new-user-modal').addEventListener('click', closeModal);
    $('cancel-new-user-btn').addEventListener('click', closeModal);
    modal.addEventListener('click', (e) => {
      if (e.target === modal) closeModal();
    });

    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const displayName = $('new-user-name').value.trim();
      if (!displayName) return;

      const artists = $('new-user-artists')
        .value.split(',')
        .map((s) => s.trim())
        .filter(Boolean);

      const submitBtn = $('submit-new-user-btn');
      submitBtn.disabled = true;

      try {
        const res = await apiRequest('/api/users', {
          method: 'POST',
          body: JSON.stringify({
            display_name: displayName,
            preferred_languages: Array.from(modalLangs),
            preferred_genres: Array.from(modalGenres),
            preferred_artists: artists,
          }),
        });

        const newUser = res.user || res;
        const newId = getUserId(newUser);
        closeModal();
        showToast(`Created profile "${displayName}"`, 'success');

        const usersRes = await apiRequest('/api/users');
        state.meta.users = Array.isArray(usersRes) ? usersRes : usersRes.users || [newUser];
        if (newId) state.activeUserId = newId;
        renderUserSwitcher();
        await onUserChanged(state.activeUserId);
      } catch (err) {
        showToast(`Could not create user: ${err.message}`, 'error');
      } finally {
        submitBtn.disabled = false;
      }
    });
  }

  /* ==================== BOOTSTRAP ==================== */
  document.addEventListener('DOMContentLoaded', () => {
    initTabs();
    initMoodPad();
    initStudioControls();
    initSearch();
    initMiniPlayer();
    initBenchmarksView();
    initProfileView();
    initNewUserModal();
    loadMeta();
  });
})();

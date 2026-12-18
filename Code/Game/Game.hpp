#pragma once
#include "Game/Gamecommon.hpp"
#include "Game/App.hpp"
#include "Engine/Renderer/Camera.hpp"
#include "Engine/Math/AABB2.hpp"
#include "Engine/Core/Vertex_PCU.hpp"
#include "Engine/Audio/AudioSystem.hpp"

#include <vector>

class Clock;
class Entity;

class Game 
{
public:
	Game();
	~Game();

	void Update();
	void Render() const;

	void AdjustForPauseAndTimeDistortion();

public:
	bool m_openDevConsole = false;
	bool m_isInAttractMode;
	Clock* m_gameClock;
	//Camera m_gameCamera;
	Camera m_screenCamera;

	Entity* m_player;

private:
	void AttractModeUpdate();
	void AttractModeRender() const;
	void PrintGameControlToDevConsole();
	void DebugRenderSystemInputUpdate();

private:
	bool m_useDenoiser       = true;  // B: neural denoiser
	bool m_denoiseOnGpu      = true;  // G: Vulkan compute KPCN vs ONNX Runtime on the CPU
public:
	// L: wait for the GPU at the end of every frame. With the GPU saturated back to back,
	// the denoiser passes intermittently stall for ~5 frames (DRAM write storm, 20 FPS);
	// the small idle gap this leaves avoided most of them in testing for ~2% FPS.
	bool m_syncGpuEachFrame  = false;
	bool m_freezeCamera      = false; // F: ignore mouse / keys for the camera
	uint32_t m_giMode        = 0;     // I: 0 DI only, 1/2 debug bounce normals / radiance, 3 ReSTIR GI initial only, 4 + temporal, 5 + spatial
	// RT_BENCH=<csv>: frozen camera (RT_BENCH_POSE="x y z yaw pitch"), sweeps GI modes 0/3/4/5,
	// logs per-frame GPU times, then quits.
	FILE* m_benchFile        = nullptr;
	int   m_benchFrame       = 0;
	int   m_benchFrames      = 600;
	std::vector<uint32_t> m_benchModes;
	bool  m_quitAfterCapture = false;
	bool  m_noClamp          = false;   // RT_NOCLAMP: real-time path without the firefly clamp
private:
	mutable uint32_t m_rtFrameId = 0;
	bool m_isSlowMo;
	bool m_isUsingUserTimeScale;

	float m_userTimeScale;

	bool m_hasPlayedAttractSound = false;
	SoundPlaybackID m_attractSoundID = MISSING_SOUND_ID;

	float m_varyTime = 0.f;
};





#version 450 core

in vec3 vWorldPos;
in vec3 vNormal;
in float vHeight;
in float vWater;

uniform vec3 uCameraPos;
uniform vec3 uSunDir;
uniform float uMaxHeight;
uniform float uFogDensity;
uniform int uShowNormals;
uniform int uShowWater;
uniform float uWaterIntensity;

out vec4 FragColor;

void main() {
    vec3 N = normalize(vNormal);

    if (uShowNormals != 0) {
        FragColor = vec4(N * 0.5 + 0.5, 1.0);
        return;
    }

    float hNorm = clamp(vHeight / max(uMaxHeight, 1.0), 0.0, 1.0);
    float slope = 1.0 - clamp(N.y, 0.0, 1.0);

    // Palette bioma procedurale
    vec3 sedimentCol = vec3(0.45, 0.37, 0.26);
    vec3 grassLow    = vec3(0.18, 0.36, 0.14);
    vec3 grassHigh   = vec3(0.32, 0.45, 0.20);
    vec3 rockCol     = vec3(0.34, 0.32, 0.30);
    vec3 cliffCol    = vec3(0.22, 0.21, 0.20);
    vec3 snowCol     = vec3(0.93, 0.96, 0.99);

    // Miscela erba/sedimento in base ad altitudine
    vec3 grass = mix(grassLow, grassHigh, smoothstep(0.08, 0.42, hNorm));
    vec3 valleyFloor = mix(sedimentCol, grass, smoothstep(0.03, 0.18, hNorm));

    // Roccia esposta sui pendii ripidi
    float rockFactor = smoothstep(0.16, 0.42, slope);
    vec3 rock = mix(rockCol, cliffCol, smoothstep(0.35, 0.70, slope));
    vec3 albedo = mix(valleyFloor, rock, rockFactor);

    // Roccia alpina ad alta quota anche su pendenze medie
    float highRock = smoothstep(0.45, 0.68, hNorm);
    albedo = mix(albedo, rockCol, highRock * 0.65);

    // Neve sulle cime dove la pendenza non è verticale
    float snowAltitude = smoothstep(0.56, 0.78, hNorm);
    float snowFlatness = 1.0 - smoothstep(0.28, 0.52, slope);
    float snowMask = snowAltitude * snowFlatness;
    albedo = mix(albedo, snowCol, snowMask);

    float waterFlow = 0.0;
    float streamMask = 0.0;
    if (uShowWater != 0) {
        waterFlow = 1.0 - exp(-max(vWater, 0.0) * max(uWaterIntensity, 0.0));
        float wetMask = smoothstep(0.03, 0.25, waterFlow);
        albedo *= mix(1.0, 0.72, wetMask);
        streamMask = smoothstep(0.12, 0.65, waterFlow);
    }

    // Illuminazione direzionale + luce emisferica cielo/suolo
    vec3 L = normalize(uSunDir);
    vec3 V = normalize(uCameraPos - vWorldPos);
    vec3 H = normalize(L + V);

    float NdotL = max(dot(N, L), 0.0);
    vec3 sunColor = vec3(1.05, 0.98, 0.88);

    float hemi = 0.5 * N.y + 0.5;
    vec3 skyAmbient = vec3(0.34, 0.44, 0.58);
    vec3 groundAmbient = vec3(0.16, 0.14, 0.11);
    vec3 ambient = mix(groundAmbient, skyAmbient, hemi) * 0.65;

    // Leggero speculare soprattutto su neve e roccia umida
    float specPower = mix(16.0, 64.0, snowMask);
    float specStrength = mix(0.04, 0.22, snowMask);
    float spec = pow(max(dot(N, H), 0.0), specPower) * specStrength;

    vec3 lit = albedo * (ambient + sunColor * NdotL) + sunColor * spec;

    // Overlay rivoli e fiumi d'acqua scorrente
    if (streamMask > 0.001) {
        vec3 shallowCol = vec3(0.14, 0.50, 0.68);
        vec3 deepCol    = vec3(0.03, 0.20, 0.42);
        vec3 waterCol   = mix(shallowCol, deepCol, smoothstep(0.15, 0.90, waterFlow));

        float foam = streamMask * smoothstep(0.28, 0.62, slope) * 0.55;
        vec3 waterLit = waterCol * (ambient + sunColor * (0.25 + 0.75 * NdotL));
        waterLit = mix(waterLit, vec3(0.88, 0.94, 0.98), foam);

        float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
        waterLit = mix(waterLit, skyAmbient * 1.15, fresnel * 0.42);

        float waterSpec = pow(max(dot(N, H), 0.0), 96.0) * 0.75 * streamMask;
        lit = mix(lit, waterLit, streamMask * 0.88) + sunColor * waterSpec;
    }

    // Nebbia atmosferica esponenziale
    float dist = length(uCameraPos - vWorldPos);
    float fogFactor = 1.0 - exp(-pow(dist * uFogDensity, 1.5));
    fogFactor = clamp(fogFactor, 0.0, 1.0);
    vec3 fogColor = vec3(0.62, 0.72, 0.84);
    vec3 finalColor = mix(lit, fogColor, fogFactor);

    // Semplice tone mapping Reinhard + correzione gamma
    finalColor = finalColor / (finalColor + vec3(1.0));
    finalColor = pow(finalColor, vec3(1.0 / 2.2));

    FragColor = vec4(finalColor, 1.0);
}

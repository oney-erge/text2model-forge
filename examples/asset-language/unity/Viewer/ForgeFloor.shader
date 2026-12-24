Shader "Forge/Floor"
{
    Properties { _Color ("Background", Color) = (0.11,0.16,0.22,1) }
    SubShader
    {
        Pass
        {
            Cull Back
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"
            struct Vert { float4 vertex : POSITION; };
            struct Frag {
                float4 vertex : SV_POSITION;
                float2 horizontal : TEXCOORD0;
                float2 world : TEXCOORD1;
            };
            float4 _Color;
            Frag vert(Vert v) {
                Frag o;
                o.vertex = UnityObjectToClipPos(v.vertex);
                o.horizontal = mul((float3x3)unity_ObjectToWorld, v.vertex.xyz).xz;
                o.world = mul(unity_ObjectToWorld, v.vertex).xz;
                return o;
            }
            // Fixed world-space marks show foot slip even when the view
            // follows the pelvis. Fade subpixel cells at grazing angles.
            float lineGrid(float2 coord) {
                float2 width = max(fwidth(coord), 1e-5);
                float2 edge = abs(frac(coord + .5) - .5) / width;
                float2 mask = (1 - smoothstep(.05, .95, edge)) * (1 - smoothstep(.20, .50, width));
                return max(mask.x, mask.y);
            }
            fixed4 frag(Frag i) : SV_Target {
                float radius = dot(i.horizontal, i.horizontal);
                float spotlight = exp(-radius * .30);
                float shadow = exp(-radius * 5.5);
                float fade = saturate((20 - radius) * .2);
                float3 glow = _Color.rgb * (1 + fade * (2.2 * spotlight - 2.7 * shadow));
                float marks = .18 * lineGrid(i.world * 4) + .38 * lineGrid(i.world);
                glow += marks * float3(.09, .16, .19) * exp(-radius * .25);
                return fixed4(glow, 1);
            }
            ENDCG
        }
    }
}

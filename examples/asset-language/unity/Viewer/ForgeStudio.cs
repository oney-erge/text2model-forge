using System;
using System.Collections;
using System.IO;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.Scripting;

public sealed class ForgeStudio : MonoBehaviour
{
    [Serializable] sealed class Command { public string cmd, value; public float yaw, pitch; }
    [Serializable] sealed class Reading
    {
        public string forge = "state", status = "loading", error = "", asset = "", camera = "body";
        public bool playing = true;
        public float time, duration, speed = 1, opening, distance;
        public string[] fingerBones;
        public float[] flexion;
        public string[] digitNames = ForgePerformance.Actor.DigitNames;
        public float[] digitOpening = new float[ForgePerformance.Actor.DigitNames.Length];
    }

    public Camera view;
    public ForgePerformance preview;
    public Transform floor;
    public ForgePerformance.Actor Actor { get; private set; }
    readonly Reading state = new Reading();
    float lastEmission, yaw, pitch, endHold, zoom = 1;
    bool newAngle;
    Bounds shot;
    string requested;
    AssetBundle bundle;
    bool loading;

#if UNITY_WEBGL && !UNITY_EDITOR
    [DllImport("__Internal")] static extern void ForgeNotify(string value);
#endif

    void Start()
    {
        Application.targetFrameRate = 60;
        Application.runInBackground = false;
#if UNITY_WEBGL && !UNITY_EDITOR
        WebGLInput.captureAllKeyboardInput = false;
#else
        if (preview) Bind(preview);
#endif
        Emit();
    }

    public void Bind(ForgePerformance take)
    {
        Actor = new ForgePerformance.Actor(take);
        state.fingerBones = Array.ConvertAll(Actor.fingers, t => t.name);
        state.flexion = new float[Actor.fingers.Length];
        state.time = endHold = 0;
        state.duration = Actor.clip.length;
        state.status = "ready";
        state.error = "";
        Select(state.camera);
        Pose();
    }

    void Emit()
    {
        lastEmission = Time.unscaledTime;
#if UNITY_WEBGL && !UNITY_EDITOR
        ForgeNotify(JsonUtility.ToJson(state));
#endif
    }

    void Error(string message)
    {
        state.status = "error";
        state.error = message;
        Debug.LogError(message);
        Emit();
    }

    // Limit loading to same-directory bundles produced by the local Editor build.
    IEnumerator Load()
    {
        loading = true;
        while (requested != null)
        {
            string path = requested;
            requested = null;
            state.asset = path;
            state.status = "loading";
            state.fingerBones = Array.Empty<string>();
            state.flexion = Array.Empty<float>();
            Array.Clear(state.digitOpening, 0, state.digitOpening.Length);
            state.error = "";
            state.time = state.opening = state.distance = state.duration = 0;
            Emit();
            if (Actor != null)
            {
                Destroy(Actor.model);
                Actor = null;
                yield return null;
            }
            if (bundle) yield return bundle.UnloadAsync(true);
            bundle = null;
            using (var request = UnityWebRequestAssetBundle.GetAssetBundle(new Uri(new Uri(Application.absoluteURL), path)))
            {
                yield return request.SendWebRequest();
                if (request.result != UnityWebRequest.Result.Success)
                    Error("Unity could not load " + path + " (" + request.error + ").");
                else
                {
                    try
                    {
                        bundle = DownloadHandlerAssetBundle.GetContent(request);
                        var take = bundle.LoadAsset<ForgePerformance>("performance");
                        if (!take) throw new InvalidDataException("Missing performance in " + path);
                        Bind(take);
                        Emit();
                    }
                    catch (Exception ex) { Error(ex.Message); }
                }
            }
        }
        loading = false;
    }

    [Preserve]
    public void Control(string json)
    {
        var command = JsonUtility.FromJson<Command>(json);
        float.TryParse(command.value, System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture, out float value);
        if (!float.IsFinite(value)) return;
        switch (command.cmd)
        {
            case "load":
                if (command.value == null || !Regex.IsMatch(command.value, @"\Amodels/[A-Za-z0-9_-]+\.bundle\z"))
                { Error("Choose a local performance bundle."); return; }
                requested = command.value;
                if (!loading) StartCoroutine(Load());
                return;
            case "play":
                if (state.time >= state.duration) state.time = endHold = 0;
                state.playing = true;
                break;
            case "pause": state.playing = false; break;
            case "seek": state.time = Mathf.Clamp(value, 0, state.duration); endHold = 0; break;
            case "speed": state.speed = Mathf.Clamp(value, .05f, 3); break;
            case "camera": Select(command.value); break;
            case "orbit": yaw += command.yaw; pitch = Mathf.Clamp(pitch + command.pitch, -85, 85); newAngle = true; break;
            case "zoom": zoom = Mathf.Clamp(value * zoom, .18f, 5); break;
            default: return;
        }
        Pose();
        Emit();
    }

    void Select(string name)
    {
        int side = Actor?.side ?? 1;
        newAngle = true;
        zoom = 1;
        pitch = 5;
        switch (name)
        {
            case "hand":
                yaw = Actor?.handCamera.x ?? side * 90;
                pitch = Actor?.handCamera.y ?? 0;
                break;
            case "side": yaw = side * 124; pitch = -9; break;
            case "palm":
                yaw = (Actor?.handCamera.x ?? side * 90) + side * 55;
                pitch = (Actor?.handCamera.y ?? 0) - 48;
                break;
            case "face": yaw = 12; pitch = 0; break;
            case "rear": yaw = 157; pitch = 7; break;
            default: name = "body"; yaw = Actor?.bodyYaw ?? side * 51; pitch = 7; break;
        }
        state.camera = name;
    }

    void Update()
    {
        if (Actor == null) return;
        if (state.playing)
        {
            float dt = Mathf.Min(Time.unscaledDeltaTime, .1f);
            if (state.time >= state.duration)
            {
                endHold += dt;
                if (endHold >= .35f) state.time = endHold = 0;
            }
            else state.time = Mathf.Min(state.duration, state.time + dt * state.speed);
            Pose();
        }
        if (Time.unscaledTime - lastEmission >= .065f) Emit();
    }

    void Pose()
    {
        var actor = Actor;
        if (actor == null) return;
        actor.Sample(state.time);
        actor.Flexion(state.flexion);
        state.opening = actor.FingerOpening(state.digitOpening);
        state.distance = actor.SocketOffset().magnitude;
        var center = actor.BodyCenter;
        float size = actor.height;
        float radius;
        float heading = state.camera == "face" ? actor.Heading : 0;
        var offset = Quaternion.Euler(-pitch, yaw + heading, 0) * Vector3.forward;
        var orientation = Quaternion.LookRotation(-offset, Vector3.up);
        floor.position = new Vector3(center.x, 0, center.z);
        if (state.camera == "palm")
        {
            // Keep the shaft steady during a swing. Limit foreground occlusion
            // by the far arm and torso while inspecting the contact surfaces.
            var delta = actor.hand.rotation * Quaternion.Inverse(actor.gripBasis);
            orientation = delta * orientation;
            offset = delta * offset;
            center = actor.hand.TransformPoint(actor.heldOffset);
            radius = size * .13f * Mathf.Max(1, 1.05f / view.aspect);
        }
        else if (state.camera == "hand" || state.camera == "side")
        {
            center = actor.hand.TransformPoint(actor.heldOffset);
            radius = size * .135f * Mathf.Max(1, 1.05f / view.aspect);
        }
        else if (state.camera == "face")
        {
            center = actor.head.position + Vector3.up * (.04f * size);
            radius = size * .15f * Mathf.Max(1, 1.05f / view.aspect);
        }
        else
        {
            if (newAngle)
            {
                shot = actor.Shot(orientation);
                newAngle = false;
            }
            center += orientation * new Vector3(shot.center.x, shot.center.y, 0);
            radius = 1.09f * Mathf.Max(shot.extents.y, shot.extents.x / view.aspect);
        }
        view.orthographicSize = radius / zoom;
        view.nearClipPlane = state.camera == "palm" ? size * 2.36f : .01f;
        float distance = 2.5f * size;
        if (offset.y > .001f && state.camera != "palm")
        {
            // At low angles the lower edge of an orthographic near plane
            // can start underground. Pull it back without changing framing.
            float bottom = center.y - view.orthographicSize * Mathf.Sqrt(Mathf.Max(0, 1 - offset.y * offset.y));
            distance = Mathf.Max(distance, view.nearClipPlane - bottom / offset.y);
        }
        view.farClipPlane = Mathf.Max(30, distance + 4 * size);
        float span = distance + view.orthographicSize * (1 + view.aspect) + 4 * size;
        // Unity's built-in plane spans ten local units.
        floor.localScale = new Vector3(span / 5, 1, span / 5);
        view.transform.position = center + offset * distance;
        view.transform.rotation = orientation;
    }

#if UNITY_EDITOR || !UNITY_WEBGL
    // The portable scene also works from Play mode without an HTML parent.
    static readonly string[] Views = { "body", "hand", "palm", "side", "face", "rear" };
    static readonly string[] Labels = { "Body", "Grip", "Palm", "Side", "Face", "Rear" };
    static readonly string[] Rates = { "¼×", "½×", "1×" };

    void OnGUI()
    {
        if (Actor == null || !preview) return;
        var e = Event.current;
        if (e.mousePosition.y < Screen.height - 83 && GUIUtility.hotControl == 0)
        {
            if (e.type == EventType.MouseDrag && e.button == 0)
            {
                yaw -= e.delta.x * .4f;
                pitch = Mathf.Clamp(pitch + e.delta.y * .35f, -85, 85);
                newAngle = true;
                Pose();
                e.Use();
            }
            if (e.type == EventType.ScrollWheel)
            {
                zoom = Mathf.Clamp(zoom * Mathf.Exp(-.04f * e.delta.y), .18f, 5);
                Pose();
                e.Use();
            }
        }
        GUILayout.BeginArea(new Rect(8, Screen.height - 78, Screen.width - 16, 70), GUI.skin.box);
        GUILayout.BeginHorizontal();
        if (GUILayout.Button(state.playing ? "Pause" : "Play", GUILayout.Width(64)))
            Control(state.playing ? "{\"cmd\":\"pause\"}" : "{\"cmd\":\"play\"}");
        float time = GUILayout.HorizontalSlider(state.time, 0, state.duration);
        if (Mathf.Abs(time - state.time) > .0001f)
        {
            state.time = time;
            state.playing = false;
            endHold = 0;
            Pose();
        }
        GUILayout.Label($"{state.time:F2} / {state.duration:F2} s", GUILayout.Width(110));
        GUILayout.EndHorizontal();
        GUILayout.BeginHorizontal();
        int current = Array.IndexOf(Views, state.camera);
        int next = GUILayout.Toolbar(current, Labels);
        if (next != current) { Select(Views[next]); Pose(); }
        int rate = GUILayout.Toolbar(state.speed < .5f ? 0 : state.speed < 1 ? 1 : 2, Rates);
        state.speed = .25f * (1 << rate);
        if (GUILayout.Button("Reset")) { Select(state.camera); Pose(); }
        GUILayout.EndHorizontal();
        GUILayout.EndArea();
    }
#endif
}

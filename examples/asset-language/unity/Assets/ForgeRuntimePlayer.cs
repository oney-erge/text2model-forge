using System;
using UnityEngine;

// One imported body plays the authored sequence. The carrier accumulates root travel once.
public sealed class ForgeRuntimePlayer : MonoBehaviour
{
    [Serializable] public sealed class MotionSample { public float time, x, y, z; }
    [Serializable] public sealed class Track { public string root_policy; public MotionSample[] root_motion_samples; }
    public GameObject binding;
    public Transform root;
    public Transform carrier;
    public AnimationClip[] clips;
    public Transform[] bones;
    public Track[] tracks;
    public Camera view;
    public Vector3 viewOffset = new Vector3(5, 2, -6);
    public int Current { get; private set; }
    public float TimeInClip { get; private set; }
    public bool Complete { get; private set; }
    public bool Playing { get; set; }
    public float MaxBoundaryGap { get; private set; }
    public float MaxBoneBoundaryGap { get; private set; }
    Vector3 originalPosition, phasePosition;
    bool initialized;

    public void ResetSequence()
    {
        if (!initialized) { originalPosition = carrier.position; initialized = true; }
        carrier.position = originalPosition;
        Current = 0;
        TimeInClip = 0;
        Complete = false;
        MaxBoundaryGap = 0;
        MaxBoneBoundaryGap = 0;
        Playing = true;
        phasePosition = carrier.position;
        Sample();
    }

    public static Vector3 Offset(Transform root, Track track, float time)
    {
        if (track.root_policy != "in_place" || track.root_motion_samples == null || track.root_motion_samples.Length == 0) return Vector3.zero;
        var samples = track.root_motion_samples;
        int i = Array.FindIndex(samples, s => s.time >= time);
        if (i < 0) i = samples.Length - 1;
        var a = samples[Mathf.Max(i - 1, 0)];
        var b = samples[i];
        var fraction = b.time > a.time ? Mathf.Clamp01((time - a.time) / (b.time - a.time)) : 0;
        // glTFast converts right-handed glTF coordinates to Unity by reflecting X.
        Vector3 local = Vector3.Lerp(new Vector3(-a.x, a.y, a.z), new Vector3(-b.x, b.y, b.z), fraction);
        return root.parent ? root.parent.TransformVector(local) : local;
    }

    void Sample()
    {
        clips[Current].SampleAnimation(binding, TimeInClip);
        carrier.position = phasePosition + Offset(root, tracks[Current], TimeInClip);
        if (!view) return;
        view.transform.position = root.position + viewOffset;
        view.transform.LookAt(root.position + Vector3.up * .3f);
    }

    void Next()
    {
        var previous = root.position;
        var pose = Array.ConvertAll(bones, b => b.position);
        if (++Current == clips.Length)
        {
            Current--;
            Complete = true;
            Playing = false;
            return;
        }
        TimeInClip = 0;
        phasePosition = carrier.position;
        Sample();
        // Independent exported phases start from their own root origin. Preserve
        // the end of the previous phase by translating the same carrier object.
        phasePosition += previous - root.position;
        Sample();
        MaxBoundaryGap = Mathf.Max(MaxBoundaryGap, Vector3.Distance(previous, root.position));
        for (int i = 0; i < bones.Length; i++)
            MaxBoneBoundaryGap = Mathf.Max(MaxBoneBoundaryGap, Vector3.Distance(pose[i], bones[i].position));
    }

    public void Advance(float seconds)
    {
        if (Complete || seconds < 0) return;
        while (seconds > 0 && !Complete)
        {
            float remaining = clips[Current].length - TimeInClip;
            float step = Mathf.Min(seconds, remaining);
            TimeInClip += step;
            seconds -= step;
            Sample();
            if (TimeInClip >= clips[Current].length - 1e-6f) Next();
        }
    }

    void Update() { if (Playing) Advance(UnityEngine.Time.deltaTime); }
}

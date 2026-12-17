#ifndef GRAVITY_DRIFT_FFI_H
#define GRAVITY_DRIFT_FFI_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GdSimHandle GdSimHandle;

GdSimHandle *gd_sim_create(const char *runtime_dir, int attract_mode);
void gd_sim_destroy(GdSimHandle *handle);

int gd_sim_step(GdSimHandle *handle, double dt);
void gd_sim_inject_well(GdSimHandle *handle, double x, double y, double z, double mass, double radius);
void gd_sim_inject_well_auto(GdSimHandle *handle);
void gd_sim_clear_wells(GdSimHandle *handle);
void gd_sim_set_attract(GdSimHandle *handle, int enabled);
void gd_sim_set_paused(GdSimHandle *handle, int paused);
int gd_sim_reset(GdSimHandle *handle, int keep_attract);

/* Returns newly allocated UTF-8 JSON snapshot; caller must free via gd_sim_free_string. */
char *gd_sim_snapshot_json(const GdSimHandle *handle);
void gd_sim_free_string(char *s);

#ifdef __cplusplus
}
#endif

#endif /* GRAVITY_DRIFT_FFI_H */

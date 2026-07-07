import { createStore } from "/js/AlpineStore.js";
import * as API from "/js/api.js";

const API_BASE = "/plugins/a0_reranker";

export const store = createStore("rerankerConfig", {
  testing: false,
  result: null,

  canTest(config) {
    return !!(config && (config.rerank_endpoint || "").trim());
  },

  async testConnection(config) {
    this.testing = true;
    this.result = null;
    try {
      this.result = await API.callJsonApi(`${API_BASE}/test_connection`, { config });
    } catch (e) {
      this.result = { success: false, message: e && e.message ? e.message : String(e) };
    } finally {
      this.testing = false;
    }
  },
});

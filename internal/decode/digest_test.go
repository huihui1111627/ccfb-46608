package decode

import "encoding/json"

// stableDigest 把响应编码成确定性 JSON 字符串，用于结果一致性比对。
func stableDigest(resp *Response) string {
	b, err := json.Marshal(resp)
	if err != nil {
		panic(err)
	}
	return string(b)
}
